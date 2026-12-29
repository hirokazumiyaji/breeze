//! Keeps conversations on disk, so that a restart or a full KV cache does not make the
//! model read them again.

use std::fs::{self, DirBuilder, File};
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;
use std::time::SystemTime;

use breeze_models::{FULL, Model, SLIDING, Tile};

use crate::convert::{Sha256, hex};
use crate::generate::PROMPT_TILE;

/// Tokens per file.
pub(crate) const BLOCK: usize = 256;
pub(crate) const TILES: usize = BLOCK / PROMPT_TILE;
/// The file for texts that Muse has split unlike the tokenizer.
const OWN_TEXTS: &str = "own-texts";

/// The files of a text and what belongs into the last ones.
type Text = (Vec<PathBuf>, Vec<Vec<u8>>);

pub struct DiskCache {
    directory: PathBuf,
    /// Stands for this build and this model. Others compute other values.
    identity: [u8; 32],
    writer: SyncSender<Text>,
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
        create(&directory)?;
        let folder = Folder {
            directory: PathBuf::from(&directory),
            limit,
        };
        // It takes a text only after it has written the last one, see `flush`.
        let (writer, texts) = sync_channel::<Text>(0);
        thread::spawn(move || {
            let mut failed = false;
            for (files, blocks) in texts {
                let result = folder.keep(&files, &blocks);
                if let Err(error) = &result
                    && !failed
                {
                    eprintln!("cannot keep the conversation on disk: {error}");
                }
                failed = result.is_err();
            }
        });
        Ok(Self {
            directory,
            identity: hasher.finalize(),
            writer,
        })
    }

    /// One file for each whole block of a text. A name stands for all tokens up to the end
    /// of its block, so texts share the files before their first difference.
    pub(crate) fn files(&self, text: &[u32]) -> Vec<PathBuf> {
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

    /// Hands over the last blocks of a text, which counts as used now. One thread writes the
    /// blocks of all requests, so that those of a text come in order.
    pub(crate) fn save(&self, text: &[u32], blocks: Vec<Vec<u8>>) {
        // Without the thread, requests go on as if there was no disk.
        let _ = self.writer.send((self.files(text), blocks));
    }

    /// Waits until everything is on disk that this thread has handed over.
    pub(crate) fn flush(&self) {
        self.save(&[], Vec::new());
    }

    #[cfg(feature = "serve")]
    pub(crate) fn own_texts(&self) -> PathBuf {
        self.directory.join(OWN_TEXTS)
    }
}

/// Creates the folder, which only the user may open, if it is not there.
fn create(directory: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true).mode(0o700).create(directory)
}

/// What the thread needs that writes the files.
struct Folder {
    directory: PathBuf,
    /// Most bytes that the files may take.
    limit: u64,
}

impl Folder {
    fn keep(&self, files: &[PathBuf], blocks: &[Vec<u8>]) -> io::Result<()> {
        if !blocks.is_empty() {
            // The user may have deleted it.
            create(&self.directory)?;
        }
        for (index, block) in (files.len() - blocks.len()..).zip(blocks) {
            // A file is useless without those before it. Texts that fit into memory but not
            // on the disk would also push each other out there in each request.
            if index > 0 && !files[index - 1].exists() {
                break;
            }
            if !files[index].exists() {
                self.write(&files[index], block)?;
            }
        }
        // So those before it count as used later.
        for file in files.iter().rev() {
            if let Ok(file) = File::open(file) {
                file.set_modified(SystemTime::now())?;
            }
        }
        if blocks.is_empty() {
            Ok(())
        } else {
            self.trim()
        }
    }

    fn write(&self, file: &Path, block: &[u8]) -> io::Result<()> {
        let part = self.directory.join(std::process::id().to_string());
        let mut output = File::create(&part)?;
        output.write_all(block)?;
        // After a power failure a file must not have its name without its content.
        output.sync_all()?;
        fs::rename(part, file)
    }

    /// Deletes the files that nobody has used for the longest time.
    fn trim(&self) -> io::Result<()> {
        let mut files = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let metadata = entry.metadata()?;
            files.push((metadata.modified()?, metadata.len(), entry.path()));
        }
        files.retain(|(.., path)| !path.ends_with(OWN_TEXTS));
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

/// Fills the missing tiles of a text in the full layers and in the sliding ones with what
/// its files have. Forgets the files from a damaged one on and returns false.
pub(crate) fn load<M: Model>(
    model: &mut M,
    files: &mut Vec<PathBuf>,
    tiles: &[Tile],
    missing: &[Vec<usize>; 2],
) -> bool {
    let sizes = model.tile_sizes();
    for layers in [FULL, SLIDING] {
        for part in missing[layers].chunk_by(|a, b| a + 1 == *b && b % TILES > 0) {
            let block = part[0] / TILES;
            // See `Model::export_tiles`.
            let start = layers * TILES * sizes[FULL] + part[0] % TILES * sizes[layers];
            let mut saved = vec![0; part.len() * sizes[layers]];
            let file = File::open(&files[block]);
            let read = file.and_then(|file| file.read_exact_at(&mut saved, start as u64));
            let places = Vec::from_iter(part.iter().map(|index| tiles[*index][layers]));
            if read.is_err() || model.import_tiles(layers, &places, &saved).is_err() {
                // The request replaces a damaged file.
                let _ = fs::remove_file(&files[block]);
                files.truncate(block);
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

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

    /// The sliding layers see five tiles and only keep this many of 128.
    fn forgetful(folder: &Path, places: usize) -> Server {
        let model = ScriptedModel::new(reply as fn(&[u32], usize) -> Vec<u32>);
        let model = model.with_sliding(places, 5 * PROMPT_TILE);
        Worker::new(model).with_disk_cache(Some(disk(folder, 100)))
    }

    /// Asks a question of this many tokens after instructions of 62 whole tiles. The disk
    /// has the first 60 of them.
    fn instruct(server: &Server, question: u32, tokens: usize) -> usize {
        ask(server, &[&[9; 4000][..], &vec![question; tokens]].concat()) / PROMPT_TILE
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
    fn a_text_goes_to_disk_while_the_model_reads_it() {
        let folder = folder("early");
        let (start, prompt) = (start(&folder, 100), prompt(9, 1, 5));
        let end = Instant::now() + Duration::from_secs(10);
        let mut wait = |_| {
            while names(&folder).len() < 5 {
                assert!(Instant::now() < end);
                std::thread::yield_now();
            }
            true
        };
        let result = start.run_stream(&prompt, 20, &[], &AtomicBool::new(false), &mut wait);
        assert_eq!(result.unwrap().0.tokens, reply(&prompt, 0));
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_reply_goes_to_disk() {
        let folder = folder("reply");
        let mut chat = vec![9; 250];
        assert_eq!(ask(&start(&folder, 100), &chat), 0);
        chat.extend(reply(&chat, 0));
        assert_eq!(ask(&start(&folder, 100), &chat), 256);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn agents_that_read_their_instructions_together_leave_no_gap() {
        for round in 0..10 {
            let folder = folder("together");
            let server = forgetful(&folder, [128, 64][round % 2]);
            let together = Barrier::new(4);
            std::thread::scope(|scope| {
                for question in 1..5 {
                    let (server, together) = (&server, &together);
                    scope.spawn(move || {
                        together.wait();
                        ask(server, &[&[9; 4000][..], &[question; 300]].concat());
                    });
                }
            });
            for question in 1..5 {
                let prompt = [&[9; 4000][..], &[question; 300]].concat();
                assert_eq!(ask(&start(&folder, 100), &prompt), 4096);
            }
            fs::remove_dir_all(folder).unwrap();
        }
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
        assert!(!folder.join("cache").exists());
        // The next one goes to disk again.
        ask(&server, &prompt(8, 1, 5));
        assert_eq!(names(&folder).len(), 5);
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
        let cache = folder.join("cache");
        let list = cache.join(OWN_TEXTS);
        fs::create_dir(cache).unwrap();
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
    fn a_file_that_nobody_can_replace_does_not_stop_a_request() {
        let folder = folder("stays");
        ask(&start(&folder, 100), &prompt(9, 1, 5));
        let file = &disk(&folder, 100).files(&prompt(9, 1, 5))[1];
        fs::remove_file(file).unwrap();
        fs::create_dir(file).unwrap();
        for _ in 0..2 {
            assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 5)), 256);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_sliding_layers_get_back_what_they_have_lost() {
        let folder = folder("window");
        let server = forgetful(&folder, 20);
        // After a long question the last two tiles are neither in memory nor on the disk.
        for (question, tokens, hit) in [(1, 1000, 0), (2, 2000, 62), (3, 1000, 60), (4, 1000, 62)] {
            assert_eq!(instruct(&server, question, tokens), hit, "{question}");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_damaged_window_is_replaced() {
        let folder = folder("damaged-window");
        let server = forgetful(&folder, 20);
        assert_eq!(instruct(&server, 1, 2000), 0);
        let file = &disk(&folder, 100).files(&[9; 4000])[14];
        fs::write(file, "damaged").unwrap();
        for (question, hit) in [(2, 56), (3, 62)] {
            assert_eq!(instruct(&server, question, 1000), hit);
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_long_text_comes_back_with_the_window_at_its_end() {
        let folder = folder("long");
        let mut chat = Vec::from_iter(0..6000);
        assert_eq!(ask(&forgetful(&folder, 20), &chat), 0);
        let server = forgetful(&folder, 20);
        assert_eq!(ask(&server, &chat), 5888);
        // The sliding layers have not got what comes before the window.
        chat.truncate(2000);
        assert_eq!(ask(&server, &chat), 1792);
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
        assert_eq!(ask(&start(&folder, 100), &prompt(9, 1, 6)), 1024);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn random_requests_of_several_clients_match_a_model_without_a_cache() {
        let folder = folder("random");
        let [returns, restored] = random_conversations(3, [47, 47], &|| Some(disk(&folder, 5)));
        assert!(returns > 200 && restored > 50, "{returns} {restored}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn random_requests_match_although_the_sliding_layers_forget() {
        let folder = folder("forget");
        let [returns, restored] = random_conversations(3, [94, 45], &|| Some(disk(&folder, 5)));
        assert!(returns > 200 && restored > 50, "{returns} {restored}");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_folder_stays_alone_when_there_is_nothing_to_write() {
        let folder = folder("alone");
        let disk = disk(&folder, 100);
        fs::remove_dir(folder.join("cache")).unwrap();
        // The thread takes the second one after it is done with the first.
        for _ in 0..2 {
            disk.flush();
        }
        assert!(!folder.join("cache").exists());
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn requests_succeed_when_the_disk_does_not_take_anything() {
        let folder = folder("full");
        let (server, forgets) = (start(&folder, 100), forgetful(&folder, 20));
        fs::remove_dir(folder.join("cache")).unwrap();
        fs::write(folder.join("cache"), "").unwrap();
        for number in 1..3 {
            assert_eq!(ask(&server, &prompt(number, 1, 5)), 0);
            assert_eq!(instruct(&forgets, number, 2000), 0);
        }
        assert!(DiskCache::new(folder.join("cache"), &folder.join("model"), 1).is_err());
        fs::remove_dir_all(folder).unwrap();
    }
}
