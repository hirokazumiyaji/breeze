//! Decides which request uses the model next and which texts the KV cache holds.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::generate::PROMPT_TILE;

/// Every request can count on room for a reply of this many tokens. A longer one
/// goes on while the others leave enough.
const REPLY: usize = 8192;
/// A request asks for more room when it has only this much left.
const MARGIN: usize = 1024;

#[derive(Default)]
pub(crate) struct Text {
    pub(crate) tokens: Vec<u32>,
    /// The tiles of the KV cache that hold them or wait for the next ones.
    pub(crate) tiles: Vec<u32>,
}

struct Running {
    text: Text,
    /// How many tokens its prompt has.
    prompt: usize,
    /// How many tiles the text gets, if necessary after other requests have ended.
    promised: usize,
    /// How many it takes at most.
    longest: usize,
    /// What the clock shows when it should go next.
    due: Duration,
    /// Others have to end before this request can go on.
    paused: bool,
}

/// The requests that share a model, and the texts that share its KV cache. A tile
/// that is part of several texts never changes.
pub(crate) struct Requests {
    tiles: usize,
    /// Texts of earlier requests. The least recently used one comes first.
    idle: Vec<Text>,
    running: BTreeMap<u64, Running>,
    /// How long all requests have used the model.
    clock: Duration,
}

impl Requests {
    pub(crate) fn new(tiles: usize) -> Self {
        Self {
            tiles,
            idle: Vec::new(),
            running: BTreeMap::new(),
            clock: Duration::ZERO,
        }
    }

    /// Adds a request with this many prompt tokens and at most this many in its reply.
    pub(crate) fn start(&mut self, prompt: usize, reply: usize) -> u64 {
        let id = self.running.last_key_value().map_or(0, |(id, _)| id + 1);
        let request = Running {
            text: Text::default(),
            prompt,
            promised: (prompt + reply.min(REPLY)).div_ceil(PROMPT_TILE),
            longest: (prompt + reply).div_ceil(PROMPT_TILE),
            due: self.clock,
            paused: false,
        };
        self.running.insert(id, request);
        id
    }

    pub(crate) fn text(&self, id: u64) -> &Text {
        &self.running[&id].text
    }

    fn request(&mut self, id: u64) -> &mut Running {
        self.running
            .get_mut(&id)
            .expect("the request has not ended")
    }

    /// The request that is due first, or the newest one of several.
    pub(crate) fn next(&self) -> Option<u64> {
        let ready = self.running.iter().filter(|(_, request)| !request.paused);
        let next = ready.rev().min_by_key(|(_, request)| request.due);
        next.map(|(id, _)| *id)
    }

    /// Adds to a text what the cache has of the prompt, and tiles for `end` tokens, but
    /// not more than the request was promised. If others may need these tiles, nothing
    /// changes and they go first until one ends.
    pub(crate) fn extend(&mut self, id: u64, prompt: &[u32], end: usize) -> bool {
        let text = self.text(id);
        let read = text.tokens.len();
        let cached = self.cached(id, prompt);
        let mut tiles = Vec::from(&text.tiles[..]);
        let mut found = &[][..];
        if cached.len() * PROMPT_TILE > read {
            // Others may use the tiles that this text has filled.
            tiles.truncate(read / PROMPT_TILE);
            tiles.extend_from_slice(&cached[read / PROMPT_TILE..]);
            found = &prompt[read..cached.len() * PROMPT_TILE];
        }
        let end = end.div_ceil(PROMPT_TILE).min(self.running[&id].promised);
        let more = end.saturating_sub(tiles.len());
        let possible = self.all_can_end(id, &tiles, more);
        let request = self.request(id);
        request.paused = !possible;
        if possible {
            request.text.tokens.extend_from_slice(found);
            request.text.tiles = tiles;
            let more = self.empty(more);
            self.request(id).text.tiles.extend(more);
        }
        possible
    }

    /// The tiles that hold most of the prompt.
    fn cached(&self, id: u64, prompt: &[u32]) -> &[u32] {
        let others = self.running.iter().filter(|(other, _)| **other != id);
        let texts = self.idle.iter().chain(others.map(|(_, other)| &other.text));
        let (prompt, _) = prompt.as_chunks::<PROMPT_TILE>();
        let hits = texts.map(|text| {
            let (tokens, _) = text.tokens.as_chunks::<PROMPT_TILE>();
            let pairs = tokens.iter().zip(prompt);
            let same = pairs.take_while(|(a, b)| a == b).count();
            &text.tiles[..text.tiles.len().min(same)]
        });
        hits.max_by_key(|tiles| tiles.len()).unwrap_or_default()
    }

    /// Whether every running request could still get what it was promised, one after
    /// the other, if this one had these tiles and some more.
    fn all_can_end(&self, id: u64, tiles: &[u32], more: usize) -> bool {
        let requests = self.running.iter().map(|(other, request)| {
            let (tiles, more) = if *other == id {
                (tiles, more)
            } else {
                (&request.text.tiles[..], 0)
            };
            (tiles, more, request.promised)
        });
        let mut requests: Vec<_> = requests.collect();
        while !requests.is_empty() {
            let mut used = vec![false; self.tiles];
            for tile in requests.iter().flat_map(|(tiles, ..)| *tiles) {
                used[*tile as usize] = true;
            }
            let more: usize = requests.iter().map(|(_, more, _)| more).sum();
            let used = used.iter().filter(|used| **used).count() + more;
            let ready = requests.iter().position(|(tiles, more, promised)| {
                promised + used <= self.tiles + tiles.len() + more
            });
            let Some(index) = ready else {
                return false;
            };
            requests.swap_remove(index);
        }
        true
    }

    /// Takes tiles from the ends of the texts that no request uses.
    fn empty(&mut self, count: usize) -> Vec<u32> {
        let mut uses = vec![0; self.tiles];
        let running = self.running.values().map(|request| &request.text);
        for tile in self.idle.iter().chain(running).flat_map(|text| &text.tiles) {
            uses[*tile as usize] += 1;
        }
        let mut empty: Vec<u32> = (0..self.tiles as u32)
            .filter(|tile| uses[*tile as usize] == 0)
            .collect();
        while empty.len() < count {
            let Some(tile) = self.idle[0].tiles.pop() else {
                self.idle.remove(0);
                continue;
            };
            uses[tile as usize] -= 1;
            if uses[tile as usize] == 0 {
                empty.push(tile);
            }
        }
        empty.truncate(count);
        empty
    }

    /// Adds what the model has read for a request in one turn. Then others go first for as
    /// long as this took, times the thousands of tokens that the request still has to read
    /// or has written, because long replies tend to go on. So short requests end soon, and
    /// long ones never stop.
    pub(crate) fn advance(&mut self, id: u64, tokens: &[u32], used: Duration) {
        self.clock += used;
        let clock = self.clock;
        let request = self.request(id);
        request.text.tokens.extend_from_slice(tokens);
        let work = request.prompt.abs_diff(request.text.tokens.len());
        request.due = clock + used * work as u32 / 1000;
    }

    /// How many tokens the text of a request may have.
    pub(crate) fn limit(&mut self, id: u64) -> usize {
        let Running {
            text,
            promised,
            longest,
            ..
        } = &self.running[&id];
        let (promised, longest) = (*promised, *longest);
        if promised < longest && text.tokens.len() + MARGIN > promised * PROMPT_TILE {
            let tiles = Vec::from(&text.tiles[..]);
            self.request(id).promised = longest.min(promised + REPLY / PROMPT_TILE);
            if !self.all_can_end(id, &tiles, 0) {
                self.request(id).promised = promised;
            }
        }
        self.running[&id].promised * PROMPT_TILE
    }

    /// Ends a request. Later ones can use its text if the cache is intact.
    pub(crate) fn finish(&mut self, id: u64, intact: bool) {
        let ended = self.running.remove(&id);
        for request in self.running.values_mut() {
            request.paused = false;
        }
        match ended {
            Some(Running { mut text, .. }) if intact => {
                let whole = text.tokens.len() / PROMPT_TILE;
                text.tiles.truncate(whole);
                text.tokens.truncate(whole * PROMPT_TILE);
                self.idle.retain(|idle| {
                    let tokens = &idle.tokens[..idle.tiles.len() * PROMPT_TILE];
                    !text.tokens.starts_with(tokens)
                });
                self.idle.push(text);
            }
            _ => self.forget(),
        }
    }

    pub(crate) fn forget(&mut self) {
        self.idle.clear();
    }
}

#[cfg(test)]
impl Requests {
    /// How many requests wait for room.
    pub(crate) fn paused(&self) -> usize {
        let running = self.running.values();
        running.filter(|request| request.paused).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: Duration = Duration::from_millis(1);

    /// Runs one request alone. Returns how many tokens of its text it did not read.
    fn run(requests: &mut Requests, text: &[u32]) -> usize {
        let id = requests.start(text.len(), 0);
        assert!(requests.extend(id, &text[..text.len() - 1], text.len()));
        let cached = requests.text(id).tokens.len();
        requests.advance(id, &text[cached..], STEP);
        requests.finish(id, true);
        cached
    }

    /// A text of these tokens, each of which fills some tiles.
    fn text(parts: &[(u32, usize)]) -> Vec<u32> {
        let parts = parts
            .iter()
            .map(|(token, tiles)| vec![*token; tiles * PROMPT_TILE]);
        parts.collect::<Vec<_>>().concat()
    }

    #[test]
    fn texts_share_their_common_beginning() {
        let mut requests = Requests::new(10);
        assert_eq!(run(&mut requests, &text(&[(1, 4), (2, 3)])), 0);
        assert_eq!(run(&mut requests, &text(&[(1, 4), (3, 3)])), 256);
        // Apart from each other they would need 14 tiles.
        assert_eq!(run(&mut requests, &text(&[(1, 4), (2, 3)])), 384);
        assert_eq!(run(&mut requests, &text(&[(1, 4), (3, 3)])), 384);
        // The last token is read again, because nobody keeps its prediction.
        assert_eq!(run(&mut requests, &[1; 256]), 192);
        assert_eq!(run(&mut requests, &[1; 257]), 256);
        assert_eq!(run(&mut requests, &[1; 64]), 0);
        assert_eq!(run(&mut requests, &[9; 100]), 0);
    }

    #[test]
    fn a_text_replaces_those_that_it_contains() {
        let mut requests = Requests::new(10);
        for tiles in [2, 3, 3, 5] {
            run(&mut requests, &text(&[(1, tiles)]));
        }
        assert_eq!(requests.idle.len(), 1);
    }

    #[test]
    fn the_least_recently_used_text_loses_its_end_first() {
        let mut requests = Requests::new(10);
        for token in [1, 2, 1] {
            run(&mut requests, &text(&[(token, 5)]));
        }
        run(&mut requests, &text(&[(3, 3)]));
        assert_eq!(run(&mut requests, &text(&[(1, 5), (0, 1)])), 320);
        assert_eq!(run(&mut requests, &text(&[(2, 5), (0, 1)])), 64);
    }

    #[test]
    fn a_failed_request_leaves_nothing() {
        let mut requests = Requests::new(20);
        let longer = text(&[(1, 4), (2, 6)]);
        for hit in [0, 0] {
            assert_eq!(run(&mut requests, &text(&[(1, 5)])), hit);
            let id = requests.start(longer.len(), 0);
            assert!(requests.extend(id, &longer, longer.len()));
            assert_eq!(requests.text(id).tokens, longer[..256]);
            requests.finish(id, false);
        }
    }

    #[test]
    fn a_request_goes_next_later_the_more_it_has_to_read() {
        let mut requests = Requests::new(1000);
        assert_eq!(requests.next(), None);
        let long = requests.start(10_000, 10);
        assert_eq!(requests.next(), Some(long));
        requests.advance(long, &[1; 1000], STEP);
        let short = requests.start(100, 10);
        for turns in [9, 8, 7] {
            for _ in 0..turns {
                assert_eq!(requests.next(), Some(short));
                requests.advance(short, &[1], STEP);
            }
            assert_eq!(requests.next(), Some(long));
            requests.advance(long, &[1; 1000], STEP);
        }
        requests.finish(short, true);
        assert_eq!(requests.next(), Some(long));
    }

    #[test]
    fn a_new_request_goes_before_one_that_has_read_its_prompt() {
        let mut requests = Requests::new(1000);
        let reply = requests.start(100, 10);
        requests.advance(reply, &[1; 100], STEP);
        let new = requests.start(100, 10);
        assert_eq!(requests.next(), Some(new));
    }

    #[test]
    fn a_long_prompt_goes_on_however_many_short_requests_come() {
        let mut requests = Requests::new(1000);
        let long = requests.start(10_000, 10);
        for _ in 0..8 {
            requests.start(100, 10);
        }
        let mut turns = 0;
        while requests.text(long).tokens.len() < 10_000 {
            let next = requests.next().unwrap();
            requests.advance(next, &[1; 1000], STEP);
            if next != long {
                requests.finish(next, true);
                requests.start(100, 10);
            }
            turns += 1;
            assert!(turns < 150);
        }
    }

    #[test]
    fn a_reply_gets_its_share_after_a_long_prompt() {
        // What another one has written counts, because long replies tend to go on.
        for (prompt, written, share) in [(20_000, 0, 45..56), (500, 3000, 20..31)] {
            let mut requests = Requests::new(1000);
            let mut turns = 0;
            let reply = requests.start(prompt, 5000);
            requests.advance(reply, &vec![1; prompt], prompt as u32 * STEP);
            requests.advance(reply, &vec![1; written], STEP);
            let other = requests.start(500, 5000);
            requests.advance(other, &[1; 500], 500 * STEP);
            for _ in 0..100 {
                let next = requests.next().unwrap();
                requests.advance(next, &[1], 80 * STEP);
                turns += i32::from(next == reply);
            }
            assert!(share.contains(&turns), "{turns}");
        }
    }

    #[test]
    fn a_request_waits_for_room_that_others_were_promised() {
        let mut requests = Requests::new(20);
        run(&mut requests, &text(&[(1, 12)]));
        // Both may need twelve tiles.
        let [first, second] = [(); 2].map(|()| requests.start(4 * PROMPT_TILE, 8 * PROMPT_TILE));
        assert!(requests.extend(first, &[], 10 * PROMPT_TILE));
        requests.advance(first, &[1; 10 * PROMPT_TILE], STEP);
        assert!(requests.extend(second, &[], 8 * PROMPT_TILE));
        assert_eq!(requests.next(), Some(second));
        // The first one needs the last two tiles to end.
        assert!(!requests.extend(second, &[], 8 * PROMPT_TILE + 1));
        assert_eq!(requests.text(second).tiles.len(), 8);
        assert_eq!(requests.next(), Some(first));
        assert!(requests.extend(first, &[], 12 * PROMPT_TILE));
        assert!(!requests.extend(second, &[], 8 * PROMPT_TILE + 1));
        requests.finish(first, true);
        assert_eq!(requests.next(), Some(second));
        assert!(requests.extend(second, &[], 12 * PROMPT_TILE));
    }

    #[test]
    fn only_one_long_reply_can_count_on_all_the_room() {
        let mut requests = Requests::new(2 * REPLY / PROMPT_TILE + 2);
        let long = [(); 2].map(|()| requests.start(PROMPT_TILE, 2 * REPLY - PROMPT_TILE));
        let short = REPLY + PROMPT_TILE;
        for id in long {
            assert_eq!(requests.limit(id), short);
            assert!(requests.extend(id, &[], short));
            requests.advance(id, &vec![1; short - MARGIN], STEP);
            assert_eq!(requests.limit(id), short);
            requests.advance(id, &[1], STEP);
        }
        assert_eq!(long.map(|id| requests.limit(id)), [2 * REPLY, short]);
        requests.finish(long[0], true);
        assert_eq!(requests.limit(long[1]), 2 * REPLY);
    }

    #[test]
    fn requests_with_the_same_beginning_read_it_once() {
        // Apart from each other they would need 99 tiles.
        let mut requests = Requests::new(60);
        let prompts = [5, 6, 7].map(|token| text(&[(1, 24), (token, 8)]));
        for prompt in &prompts {
            requests.start(prompt.len(), 10);
        }
        let mut read = 0;
        while let Some(id) = requests.next() {
            let prompt = &prompts[id as usize];
            if !requests.extend(id, prompt, 0) {
                continue;
            }
            let start = requests.text(id).tokens.len();
            let end = prompt.len().min(start + 2 * PROMPT_TILE);
            assert!(requests.extend(id, prompt, end));
            requests.advance(id, &prompt[start..end], STEP);
            read += end - start;
            if end == prompt.len() {
                requests.finish(id, true);
            }
        }
        assert_eq!(read, (24 + 3 * 8) * PROMPT_TILE);
    }
}
