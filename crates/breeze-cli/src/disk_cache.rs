//! Keeps conversations on disk, so that a restart or a full KV cache does not make the
//! model read them again.

use std::fs::{self, DirBuilder, File};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use breeze_models::{FULL, Model, SLIDING, Tile};

use crate::convert::{Sha256, hex};
use crate::generate::PROMPT_TILE;

/// Tokens per file.
const BLOCK: usize = 256;
const TILES: usize = BLOCK / PROMPT_TILE;

pub struct DiskCache {
    directory: PathBuf,
    /// Most bytes that the files may take.
    limit: u64,
    /// Stands for this build and this model. Others compute other values.
    identity: [u8; 32],
}

impl DiskCache {
    pub fn new(directory: PathBuf, model: &Path, limit: u64) -> io::Result<Self> {
        let mut files = vec![std::env::current_exe()?];
        for entry in fs::read_dir(model)? {
            let entry = entry?;
            if !entry.file_name().as_bytes().starts_with(b".") {
                files.push(entry.path());
            }
        }
        files.sort();
        let mut hasher = Sha256::new();
        for file in files {
            let metadata = fs::metadata(&file)?;
            hasher.update(file.as_os_str().as_bytes());
            hasher.update(&metadata.len().to_le_bytes());
            hasher.update(&metadata.mtime().to_le_bytes());
            hasher.update(&metadata.mtime_nsec().to_le_bytes());
        }
        Ok(Self {
            directory,
            limit,
            identity: hasher.finalize(),
        })
    }

    /// One file for each whole block of a text. A name stands for all tokens up to the end
    /// of its block, so texts share the files before their first difference.
    fn files(&self, text: &[u32]) -> Vec<PathBuf> {
        let mut name = self.identity;
        let paths = text.as_chunks::<BLOCK>().0.iter().map(|block| {
            let mut hasher = Sha256::new();
            hasher.update(&name);
            for id in block {
                hasher.update(&id.to_le_bytes());
            }
            name = hasher.finalize();
            self.directory.join(hex(&name))
        });
        paths.collect()
    }

    /// Adds to the `held` tokens of a text that the KV cache has in these tiles what the
    /// disk has of the rest. Returns how many it has then.
    pub(crate) fn load<M: Model>(
        &self,
        model: &mut M,
        tiles: &[Tile],
        held: usize,
        text: &[u32],
    ) -> usize {
        let files = self.files(text);
        let blocks = files.iter().zip(tiles.chunks(TILES)).enumerate();
        for (block, (file, tiles)) in blocks.skip(held / BLOCK) {
            if !fs::read(file).is_ok_and(|saved| restore(model, tiles, &saved).is_some()) {
                // `save` replaces a damaged file.
                let _ = fs::remove_file(file);
                return held.max(block * BLOCK);
            }
        }
        held.max(files.len() * BLOCK)
    }

    /// Keeps a text after a request that found `held` tokens of it in the KV cache.
    pub(crate) fn save<M: Model>(
        &self,
        model: &mut M,
        tiles: &[Tile],
        held: usize,
        text: &[u32],
    ) -> io::Result<()> {
        let mut builder = DirBuilder::new();
        builder
            .recursive(true)
            .mode(0o700)
            .create(&self.directory)?;
        let mut files = self.files(text);
        if held >= files.len() * BLOCK {
            return Ok(());
        }
        // Texts that fit into memory but not on the disk push each other out there. They
        // would do so in each request if it wrote more than the model has just read.
        let kept = files.iter().take_while(|file| file.exists()).count();
        if kept < held / BLOCK {
            files.truncate(kept);
        }
        // A file is useless without those before it, so they count as used later.
        let blocks: Vec<_> = files.iter().zip(tiles.chunks(TILES)).collect();
        for (file, tiles) in blocks.into_iter().rev() {
            if !file.exists() {
                let saved = model.export_tiles(tiles);
                let part = self.directory.join(std::process::id().to_string());
                let mut output = File::create(&part)?;
                output.write_all(&saved.map_err(io::Error::other)?)?;
                // After a power failure a file must not have its name without its content.
                output.sync_all()?;
                fs::rename(part, file)?;
            }
            File::open(file)?.set_modified(SystemTime::now())?;
        }
        self.trim()
    }

    /// The file for texts that Muse has split unlike the tokenizer.
    pub(crate) fn own_texts(&self) -> PathBuf {
        self.directory.join("own-texts")
    }

    /// Deletes the files that nobody has used for the longest time.
    fn trim(&self) -> io::Result<()> {
        let mut files = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let metadata = entry.metadata()?;
            files.push((metadata.modified()?, metadata.len(), entry.path()));
        }
        files.retain(|(.., path)| *path != self.own_texts());
        files.sort();
        let mut total: u64 = files.iter().map(|(_, size, _)| size).sum();
        for (_, size, path) in files {
            if total <= self.limit {
                break;
            }
            fs::remove_file(path)?;
            total -= size;
        }
        Ok(())
    }
}

/// Returns nothing if the file is damaged.
fn restore<M: Model>(model: &mut M, tiles: &[Tile], saved: &[u8]) -> Option<()> {
    let full = tiles.len() * model.tile_sizes()[FULL];
    let (full, sliding) = saved.split_at_checked(full)?;
    for (layers, saved) in [(FULL, full), (SLIDING, sliding)] {
        let tiles = Vec::from_iter(tiles.iter().map(|tile| tile[layers]));
        model.import_tiles(layers, &tiles, saved).ok()?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::generate::{
        GenerateError, INVALID, LEAVES, ScriptedModel, Worker, random_conversations,
    };

    const BYTES: u64 = BLOCK as u64 * 8;

    type Server = Worker<ScriptedModel<fn(&[u32], usize) -> Vec<u32>>>;

    /// Each token depends on everything that the model has read.
    fn reply(read: &[u32], _: usize) -> Vec<u32> {
        let step = |hash: u32, id: &u32| (hash ^ id).wrapping_mul(16_777_619);
        let hash = read.iter().fold(1, step);
        (0..20).map(|i| step(hash, &i) >> 20).collect()
    }

    fn folder(test: &str) -> PathBuf {
        let name = format!("breeze-disk-cache-{test}-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        fs::create_dir_all(folder.join("model")).unwrap();
        fs::write(folder.join("model/weights"), "weights").unwrap();
        folder
    }

    fn disk(folder: &Path, blocks: u64) -> DiskCache {
        let directory = folder.join("cache");
        DiskCache::new(directory, &folder.join("model"), blocks * BYTES).unwrap()
    }

    fn start(folder: &Path, blocks: u64) -> Server {
        let model = ScriptedModel::new(reply as fn(&[u32], usize) -> Vec<u32>);
        Worker::new(model).with_disk_cache(Some(disk(folder, blocks)))
    }

    /// Checks the reply and returns how many tokens the model did not have to read.
    fn ask(server: &Server, prompt: &[u32]) -> usize {
        let cancel = AtomicBool::new(false);
        let result = server.run_stream(prompt, 20, &[], &cancel, &mut |_| true);
        let (generated, timings) = result.unwrap();
        assert_eq!(generated.tokens, reply(prompt, 0));
        timings.cached_prompt_tokens
    }

    /// A text of five whole blocks. The first two are the same in each place, and two more
    /// in each question there.
    fn prompt(agent: u32, place: u32, question: u32) -> Vec<u32> {
        [&[agent; 600][..], &[place; 500], &[question; 300]].concat()
    }

    /// The names of the files.
    fn names(folder: &Path) -> Vec<PathBuf> {
        let files = fs::read_dir(folder.join("cache")).unwrap();
        let mut names = Vec::from_iter(files.map(|file| file.unwrap().path()));
        names.sort();
        names
    }

    #[test]
    fn conversations_survive_a_restart() {
        let folder = folder("restart");
        let mut chat = prompt(9, 1, 5);
        for hit in [0, 1280, 1536, 2048] {
            assert_eq!(ask(&start(&folder, 100), &chat), hit);
            chat.extend(reply(&chat, 0));
            chat.extend([6; 300]);
        }
        // Nobody else can read them.
        let cache = fs::metadata(folder.join("cache")).unwrap();
        assert_eq!(cache.mode() & 0o777, 0o700);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn texts_share_the_files_before_their_first_difference() {
        let folder = folder("share");
        for (place, question, hit) in [(1, 5, 0), (1, 6, 1024), (2, 5, 512), (2, 6, 1024)] {
            let server = start(&folder, 100);
            assert_eq!(ask(&server, &prompt(9, place, question)), hit);
        }
        assert_eq!(names(&folder).len(), 10);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn texts_return_after_others_took_their_place() {
        let folder = folder("return");
        let server = start(&folder, 100);
        for (place, question, hit) in [(1, 5, 0), (2, 5, 576), (1, 6, 1088), (2, 6, 1088)] {
            assert_eq!(ask(&server, &prompt(9, place, question)), hit);
        }
        assert_eq!(ask(&server, &[3; 8000]), 0);
        let mut chat = prompt(9, 1, 6);
        chat.extend(reply(&chat, 0));
        chat.extend([4; 50]);
        assert_eq!(ask(&server, &chat), 1280);
        // Then the conversation goes on in memory. The disk is not needed for that.
        fs::remove_dir_all(folder.join("cache")).unwrap();
        let end = chat.len() + 19;
        chat.extend(reply(&chat, 0));
        chat.extend([4; 9]);
        assert_eq!(ask(&server, &chat), end);
        assert!(names(&folder).is_empty());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_least_recently_used_texts_leave_the_disk() {
        for (test, blocks, sessions) in [
            (
                "order",
                10,
                &[(1, 0), (2, 0), (1, 1024), (3, 0), (1, 1024), (2, 0)][..],
            ),
            // The start of a text stays longest, because the rest needs it.
            ("part", 7, &[(1, 0), (2, 0), (1, 512), (2, 512)]),
            ("small", 2, &[(1, 0), (1, 512), (1, 512)]),
        ] {
            let folder = folder(test);
            for (question, (agent, hit)) in (5..).zip(sessions) {
                let server = start(&folder, blocks);
                assert_eq!(ask(&server, &prompt(*agent, 1, question)), *hit, "{test}");
                assert!(names(&folder).len() as u64 <= blocks);
            }
            fs::remove_dir_all(folder).unwrap();
        }
    }

    #[test]
    fn the_list_of_texts_with_tokens_of_their_own_stays() {
        let folder = folder("list");
        let list = disk(&folder, 2).own_texts();
        fs::create_dir(folder.join("cache")).unwrap();
        fs::write(&list, "9 4 2 3").unwrap();
        ask(&start(&folder, 2), &prompt(9, 1, 5));
        assert!(names(&folder).contains(&list));
        assert_eq!(names(&folder).len(), 3);
        fs::remove_dir_all(folder).unwrap();
    }

    /// Texts that fit into memory but not on the disk would write everything again and again.
    #[test]
    fn a_text_in_memory_does_not_write_again_what_others_pushed_out() {
        let folder = folder("turns");
        let server = start(&folder, 8);
        let mut chats = [1, 2].map(|agent| prompt(agent, 1, 5));
        for chat in &chats {
            assert_eq!(ask(&server, chat), 0);
        }
        let files = names(&folder);
        for _ in 0..3 {
            let chat = &mut chats[0];
            chat.extend(reply(chat, 0));
            chat.extend([6; 300]);
            assert!(ask(&server, chat) > 1400);
            assert_eq!(names(&folder), files);
        }
        assert_eq!(ask(&start(&folder, 8), &chats[1]), 1280);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_damaged_file_is_replaced() {
        let folder = folder("damaged");
        ask(&start(&folder, 100), &prompt(9, 1, 5));
        let file = &disk(&folder, 100).files(&prompt(9, 1, 5))[1];
        fs::write(file, "damaged").unwrap();
        for hit in [256, 1280] {
            assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 5)), hit);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn another_model_does_not_use_them() {
        let folder = folder("model");
        let weights = folder.join("model/weights");
        let chat = prompt(9, 1, 5);
        ask(&start(&folder, 100), &chat);
        // The Finder leaves a hidden file.
        fs::write(folder.join("model/.DS_Store"), "").unwrap();
        assert_eq!(ask(&start(&folder, 100), &chat), 1280);
        fs::write(&weights, "others").unwrap();
        assert_eq!(ask(&start(&folder, 100), &chat), 0);
        let written = File::open(&weights).unwrap();
        written.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        assert_eq!(ask(&start(&folder, 100), &chat), 0);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn only_what_the_model_has_read_goes_to_disk() {
        for (test, end) in [("start", 512), ("more", 1024)] {
            let folder = folder(test);
            let cancel = Box::leak(Box::new(AtomicBool::new(false)));
            let server = start(&folder, 100);
            LEAVES.set(Some((end, cancel)));
            let result = server.run(&prompt(9, 1, 5), 20, &[], cancel);
            assert_eq!(result.err(), Some(GenerateError::Cancelled));
            assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 5)), end, "{test}");
            fs::remove_dir_all(folder).unwrap();
        }
        let folder = folder("error");
        let result =
            start(&folder, 100).run(&prompt(9, 1, INVALID), 20, &[], &AtomicBool::new(false));
        assert!(matches!(result, Err(GenerateError::Model(_))));
        assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 6)), 0);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn random_requests_of_several_clients_match_a_model_without_a_cache() {
        let folder = folder("random");
        let [returns, restored] = random_conversations(3, true, &|| Some(disk(&folder, 5)));
        assert!(returns > 200 && restored > 50, "{returns} {restored}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn requests_succeed_when_the_disk_does_not_take_anything() {
        let folder = folder("full");
        fs::write(folder.join("cache"), "").unwrap();
        for _ in 0..2 {
            assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 5)), 0);
        }
        fs::remove_dir_all(folder).unwrap();
    }
}
