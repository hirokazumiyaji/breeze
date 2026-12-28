//! Decides which request uses the model next and which texts the KV cache holds.

use std::collections::BTreeMap;
use std::mem::take;
use std::time::{Duration, Instant};

use breeze_models::{FULL, SLIDING, SharedCache, Tile};

use crate::generate::PROMPT_TILE;
use crate::sliding::Sliding;

/// Every request can count on room for a reply of this many tokens. A longer one
/// goes on while the others leave enough.
const REPLY: usize = 8192;
/// A request asks for more room when it has only this much left.
const MARGIN: usize = 1024;
/// How long a text keeps its room after a reply if others use the model too. The next
/// request of an agent goes on with it, and most tools need less time.
const REST: Duration = Duration::from_secs(5);
/// How long the model stays ready for the next request. Then other programs can have its
/// memory.
const READY: Duration = Duration::from_secs(5 * 60);
/// How long a pass waits for replies that the last one has brought on. They need about a
/// millisecond to come back, and would otherwise wait for a pass of their own.
const PATIENCE: Duration = Duration::from_millis(20);

#[derive(Default)]
pub(crate) struct Text {
    pub(crate) tokens: Vec<u32>,
    /// The tiles of the KV cache that hold them or wait for the next ones.
    pub(crate) tiles: Vec<u32>,
}

impl Text {
    /// The tokens that the cache still has. An earlier text may have lost its last tiles.
    fn held(&self) -> &[u32] {
        let room = self.tiles.len() * PROMPT_TILE;
        &self.tokens[..self.tokens.len().min(room)]
    }
}

/// What a running request does.
#[derive(PartialEq)]
enum Phase {
    /// It reads its prompt or waits for the model.
    Waits,
    /// Its reply is part of a pass that the thread of this request runs.
    Writes(u64),
    /// It sends the tokens that a pass has written until then.
    Sends(Instant),
}

struct Running<R> {
    text: Text,
    phase: Phase,
    /// What its reply needs to go on in a pass, or what came out of the last one.
    round: Option<R>,
    /// How many tokens its prompt has.
    prompt: usize,
    /// How many tiles the text gets, if necessary after other requests have ended.
    promised: usize,
    /// How many it takes at most.
    longest: usize,
    /// What the clock shows when it should go next.
    due: Duration,
    /// There is no room for it until others have ended or rested.
    paused: bool,
}

/// The requests that share a model, and the texts that share its KV cache. A tile
/// that is part of several texts never changes.
pub(crate) struct Requests<R> {
    tiles: usize,
    /// What the sliding layers have of them.
    sliding: Sliding,
    /// Texts of earlier requests. The least recently used one comes first.
    idle: Vec<Text>,
    /// Texts that keep their room until then.
    resting: Vec<(Instant, Text)>,
    /// How long they keep it.
    pub(crate) rest: Duration,
    running: BTreeMap<u64, Running<R>>,
    /// How long all requests have used the model.
    clock: Duration,
    /// When the last request ended, or the worker started.
    ended: Instant,
}

impl<R> Requests<R> {
    /// The sliding layers have a place for every tile.
    pub(crate) fn new(tiles: usize) -> Self {
        Self::with_cache(&SharedCache {
            tiles: [tiles; 2],
            window: 0,
        })
    }

    pub(crate) fn with_cache(cache: &SharedCache) -> Self {
        Self {
            tiles: cache.tiles[FULL],
            sliding: Sliding::new(cache),
            idle: Vec::new(),
            resting: Vec::new(),
            rest: REST,
            running: BTreeMap::new(),
            clock: Duration::ZERO,
            ended: Instant::now(),
        }
    }

    /// Adds a request with this many prompt tokens and at most this many in its reply.
    pub(crate) fn start(&mut self, prompt: usize, reply: usize) -> u64 {
        let id = self.running.last_key_value().map_or(0, |(id, _)| id + 1);
        let request = Running {
            text: Text::default(),
            phase: Phase::Waits,
            round: None,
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

    /// Where the KV cache has the text of a request.
    pub(crate) fn table(&self, id: u64) -> Vec<Tile> {
        let tiles = self.text(id).tiles.iter();
        tiles.map(|tile| self.sliding.locate(*tile)).collect()
    }

    fn request(&mut self, id: u64) -> &mut Running<R> {
        self.running
            .get_mut(&id)
            .expect("the request has not ended")
    }

    /// The request that is due first, or the newest one of several.
    pub(crate) fn next(&mut self, now: Instant) -> Option<u64> {
        while self.resting.first().is_some_and(|(end, _)| *end <= now) {
            let (_, text) = self.resting.remove(0);
            self.release(text);
        }
        self.queue(now).first().copied()
    }

    /// The requests that can go on, in the order in which they do.
    fn queue(&self, now: Instant) -> Vec<u64> {
        let ready = self.running.iter().rev().filter(|(_, request)| {
            let late = matches!(request.phase, Phase::Sends(since) if since + PATIENCE <= now);
            !request.paused && !late
        });
        let mut queue = Vec::from_iter(ready.map(|(id, _)| *id));
        queue.sort_by_key(|id| self.running[id].due);
        queue
    }

    /// The request waits for the model again. A reply that only needs its next tokens can go
    /// on together with others.
    pub(crate) fn come_back(&mut self, id: u64, round: Option<R>) {
        let request = self.request(id);
        request.phase = Phase::Waits;
        request.round = round;
    }

    /// Takes the replies that go on in the next pass, which has this many rows and runs on
    /// the thread of the leader. There are none yet if others are about to come back.
    pub(crate) fn gather(&mut self, leader: u64, rows: usize, now: Instant) -> Vec<R> {
        let mut rounds = Vec::new();
        let queue = self.queue(now);
        let waits = |id: &u64| self.running[id].phase == Phase::Waits;
        if !queue.iter().all(waits) {
            return rounds;
        }
        for id in queue {
            let Running { text, round, .. } = &self.running[&id];
            let end = text.tokens.len() + rows;
            if round.is_some() && rounds.len() < rows && self.extend(id, &[], end) {
                let request = self.request(id);
                request.phase = Phase::Writes(leader);
                rounds.extend(request.round.take());
            }
        }
        rounds
    }

    /// Hands back the replies that a pass has brought on, with what the model has read for
    /// each. They share the time that it took.
    pub(crate) fn deliver(
        &mut self,
        rounds: Vec<(u64, R, Vec<u32>)>,
        used: Duration,
        now: Instant,
    ) {
        let used = used / rounds.len() as u32;
        for (id, round, read) in rounds {
            self.advance(id, &read, used);
            let request = self.request(id);
            request.phase = Phase::Sends(now);
            request.round = Some(round);
        }
    }

    /// Whether a pass goes on with the reply at the moment.
    pub(crate) fn writes(&self, id: u64) -> bool {
        matches!(self.running[&id].phase, Phase::Writes(_))
    }

    /// Whether the last pass of the reply has ended.
    pub(crate) fn sends(&self, id: u64) -> bool {
        matches!(self.running[&id].phase, Phase::Sends(_))
    }

    /// What a pass has made of a reply, after it has ended.
    pub(crate) fn written(&mut self, id: u64) -> Option<R> {
        self.request(id).round.take()
    }

    /// Adds to a text what the cache has of the prompt, and tiles for `end` tokens, but
    /// not more than the request was promised. If others may need these tiles, nothing
    /// changes and they go first until one ends. The whole prompt gets its tiles at once,
    /// because prompts that wait for each other would only take room.
    pub(crate) fn extend(&mut self, id: u64, prompt: &[u32], end: usize) -> bool {
        let possible = self.grow(id, prompt, end, 0);
        if possible {
            self.keep(id, end);
        }
        possible
    }

    /// Does what `extend` promises for the full layers. The sliding ones may still need some
    /// of the first `stored` tiles from the disk.
    fn grow(&mut self, id: u64, prompt: &[u32], end: usize, stored: usize) -> bool {
        let text = self.text(id);
        let read = text.tokens.len();
        let (cached, held) = self.cached(id, prompt, stored);
        let mut tiles = Vec::from(&text.tiles[..]);
        let mut found = &[][..];
        if held > read {
            // Others may use the tiles that this text has filled.
            tiles.truncate(read / PROMPT_TILE);
            tiles.extend_from_slice(&cached[read / PROMPT_TILE..]);
            found = &prompt[read..held];
        }
        let end = end.max(prompt.len()).div_ceil(PROMPT_TILE);
        let end = end.min(self.running[&id].promised);
        let more = end.saturating_sub(tiles.len());
        let possible = self.all_can_end(id, &tiles, more);
        self.request(id).paused = !possible;
        if possible {
            // An earlier text loses its end if this one goes on inside its last tile. Then
            // this one has everything that is left of it.
            let last = tiles.last();
            self.idle.retain(|text| text.tiles.last() != last);
            self.resting.retain(|(_, text)| text.tiles.last() != last);
            let text = &mut self.request(id).text;
            text.tokens.extend_from_slice(found);
            text.tiles = tiles;
            let more = self.empty(more);
            self.request(id).text.tiles.extend(more);
        }
        possible
    }

    /// Lets a request start after what the cache and the disk have of its prompt. The disk
    /// has the first `stored` tiles, and `load` fetches those that the full layers and the
    /// sliding ones need. If it fails, the request can try again.
    pub(crate) fn restore(
        &mut self,
        id: u64,
        prompt: &[u32],
        stored: usize,
        load: impl FnOnce(&[Tile], &[Vec<usize>; 2]) -> bool,
    ) -> bool {
        if !self.grow(id, prompt, 0, stored) {
            return false;
        }
        let text = &mut self.request(id).text;
        let read = text.tokens.len();
        let end = read.max(stored * PROMPT_TILE);
        text.tokens.extend_from_slice(&prompt[read..end]);
        let tiles = &self.running[&id].text.tiles;
        let full = Vec::from_iter(read / PROMPT_TILE..stored);
        for index in &full {
            // An earlier text may have ended inside the first one.
            self.sliding.clear(tiles[*index]);
        }
        let window = self.sliding.window(end);
        let lost = window.filter(|index| !self.sliding.has(tiles[*index]));
        let missing = [full, lost.collect()];
        self.keep(id, end);
        let loaded = load(&self.table(id), &missing);
        if !loaded {
            let text = take(&mut self.request(id).text);
            for index in &missing[SLIDING] {
                self.sliding.clear(text.tiles[*index]);
            }
        }
        loaded
    }

    /// Gives the request what the sliding layers need until its text has `end` tokens.
    fn keep(&mut self, id: u64, end: usize) {
        let mut needed = vec![false; self.tiles];
        for Running { text, .. } in self.running.values() {
            let window = self.sliding.window(text.tokens.len());
            for tile in &text.tiles[window.start..] {
                needed[*tile as usize] = true;
            }
        }
        let text = &self.running[&id].text;
        let read = text.tokens.len();
        let end = end.max(read).div_ceil(PROMPT_TILE).min(text.tiles.len());
        let tiles = &text.tiles[self.sliding.window(read).start..end];
        self.sliding.keep(tiles, &needed);
    }

    /// The tiles that hold most of the prompt, and how many of its tokens. A tile that is
    /// not full can only go on with one text, so running requests keep theirs. The sliding
    /// layers need all that they see there, unless the disk has it.
    fn cached(&self, id: u64, prompt: &[u32], stored: usize) -> (&[u32], usize) {
        let others = self.running.iter().filter(|(other, _)| **other != id);
        let others = others.map(|(_, other)| (&other.text, false));
        let earlier = self.idle.iter().chain(self.resting());
        let texts = earlier.map(|text| (text, true)).chain(others);
        let hits = texts.map(|(text, ended)| {
            let pairs = text.held().iter().zip(prompt);
            let same = pairs.take_while(|(a, b)| a == b).count();
            let whole = same / PROMPT_TILE;
            let inside = ended && whole == text.tokens.len() / PROMPT_TILE;
            let same = if inside { same } else { whole * PROMPT_TILE };
            let has = |index| index < stored || self.sliding.has(text.tiles[index]);
            let same = self.sliding.reach(same, has);
            (&text.tiles[..same.div_ceil(PROMPT_TILE)], same)
        });
        hits.max_by_key(|(_, same)| *same).unwrap_or_default()
    }

    /// Whether every running request could still get what it was promised, one after
    /// the other, if this one had these tiles and some more. An agent whose text rests
    /// comes back soon and needs room to go on. It gets as much as this one takes, so
    /// that long prompts leave enough and short ones hardly wait.
    fn all_can_end(&self, id: u64, tiles: &[u32], more: usize) -> bool {
        let requests = self.running.iter().map(|(other, request)| {
            let (tiles, more) = if *other == id {
                (tiles, more)
            } else {
                (&request.text.tiles[..], 0)
            };
            (tiles, more, request.promised)
        });
        let resting = self.resting();
        let resting = resting.map(|text| (&text.tiles[..], 0, text.tiles.len() + more));
        let mut requests: Vec<_> = requests.chain(resting).collect();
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
        let texts = self.idle.iter().chain(self.resting()).chain(running);
        for tile in texts.flat_map(|text| &text.tiles) {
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
        for tile in &empty {
            self.sliding.clear(*tile);
        }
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
    pub(crate) fn finish(&mut self, id: u64, intact: bool, now: Instant) {
        let ended = self.running.remove(&id);
        self.ended = now;
        for request in self.running.values_mut() {
            // The pass has failed.
            if request.phase == Phase::Writes(id) {
                request.phase = Phase::Sends(now);
            }
        }
        self.wake();
        match ended {
            Some(Running { mut text, .. }) if intact => {
                text.tiles.truncate(text.tokens.len().div_ceil(PROMPT_TILE));
                if self.running.is_empty() && self.resting.is_empty() {
                    self.release(text);
                } else {
                    self.resting.push((now + self.rest, text));
                }
            }
            _ => self.forget(),
        }
    }

    /// Whether no request runs, but the next one may come soon.
    pub(crate) fn stays_ready(&self, now: Instant) -> bool {
        self.running.is_empty() && now < self.ended + READY
    }

    /// Lets others have the room of a text.
    fn release(&mut self, text: Text) {
        self.idle
            .retain(|idle| !text.tokens.starts_with(idle.held()));
        self.idle.push(text);
        self.wake();
    }

    /// How long it takes until the next text has rested or a reply is late.
    pub(crate) fn pause(&self, now: Instant) -> Duration {
        let late = self
            .running
            .values()
            .filter_map(|request| match request.phase {
                Phase::Sends(since) => Some(since + PATIENCE),
                _ => None,
            });
        let rested = self.resting.first().map(|(end, _)| *end);
        let next = late.chain(rested).filter(|end| *end > now).min();
        next.map_or(self.rest, |end| end - now)
    }

    fn resting(&self) -> impl Iterator<Item = &Text> {
        self.resting.iter().map(|(_, text)| text)
    }

    /// Lets the paused requests try again.
    fn wake(&mut self) {
        for request in self.running.values_mut() {
            request.paused = false;
        }
    }

    pub(crate) fn forget(&mut self) {
        self.idle.clear();
        self.resting.clear();
    }
}

#[cfg(test)]
impl<R> Requests<R> {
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

    type Requests = super::Requests<u64>;

    /// Adds requests whose replies can go on. The newest one goes first.
    fn replies<const COUNT: usize>(requests: &mut Requests) -> [u64; COUNT] {
        [(); COUNT].map(|()| {
            let id = requests.start(0, 100);
            requests.come_back(id, Some(id));
            id
        })
    }

    fn gather(requests: &mut Requests, rows: usize, now: Instant) -> Vec<u64> {
        let leader = requests.next(now).unwrap();
        requests.gather(leader, rows, now)
    }

    /// Ends a pass in which each of these replies got a token.
    fn deliver(requests: &mut Requests, replies: &[u64], now: Instant) {
        let rounds = replies.iter().map(|id| (*id, *id, vec![1]));
        requests.deliver(rounds.collect(), STEP, now);
    }

    fn come_back(requests: &mut Requests, id: u64) {
        let round = requests.written(id);
        requests.come_back(id, round);
    }

    /// Runs one request alone. Returns how many tokens of its text it did not read.
    fn run(requests: &mut Requests, text: &[u32]) -> usize {
        let now = Instant::now();
        let id = requests.start(text.len(), 0);
        assert!(requests.extend(id, &text[..text.len() - 1], 0));
        let cached = requests.text(id).tokens.len();
        read(requests, id, &text[cached..]);
        requests.finish(id, true, now);
        cached
    }

    fn read(requests: &mut Requests, id: u64, tokens: &[u32]) {
        for batch in tokens.chunks(PROMPT_TILE) {
            let end = requests.text(id).tokens.len() + batch.len();
            assert!(requests.extend(id, &[], end));
            requests.advance(id, batch, STEP);
        }
    }

    #[test]
    fn the_model_stays_ready_for_a_while_after_the_last_request() {
        let mut requests = Requests::new(8);
        let start = Instant::now();
        assert!(requests.stays_ready(start));
        assert!(!requests.stays_ready(start + READY));
        let [first, second] = [(); 2].map(|()| requests.start(10, 10));
        requests.finish(first, true, start);
        assert!(!requests.stays_ready(start));
        let end = start + 2 * READY;
        requests.finish(second, true, end);
        assert!(requests.stays_ready(end + READY - STEP));
        assert!(!requests.stays_ready(end + READY));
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

    /// The sliding layers see two tiles and have places for five.
    fn forgetful() -> Requests {
        Requests::with_cache(&SharedCache {
            tiles: [40, 5],
            window: 2 * PROMPT_TILE,
        })
    }

    #[test]
    fn a_text_goes_on_where_the_sliding_layers_have_what_they_see() {
        for (parts, hit) in [
            (&[(1, 12), (2, 1)][..], 12),
            (&[(1, 9), (2, 1)], 9),
            (&[(1, 8), (2, 1)], 0),
        ] {
            let mut requests = forgetful();
            run(&mut requests, &text(&[(1, 12)]));
            assert_eq!(run(&mut requests, &text(parts)), hit * PROMPT_TILE);
        }
    }

    #[test]
    fn a_request_takes_from_the_disk_what_the_layers_do_not_have() {
        for (parts, stored, read, full, sliding) in [
            (&[(1, 8), (2, 4)][..], 0, 0, 0..0, 0..0),
            (&[(1, 8), (2, 4)], 4, 4, 0..0, 2..4),
            (&[(1, 8), (2, 4)], 8, 8, 0..0, 6..7),
            (&[(1, 8), (2, 4)], 12, 12, 8..12, 10..12),
            (&[(1, 9), (2, 3)], 8, 9, 0..0, 0..0),
            (&[(1, 12)], 12, 12, 0..0, 0..0),
            (&[(3, 12)], 4, 4, 0..4, 2..4),
        ] {
            let mut requests = forgetful();
            // The last five tiles have a place.
            run(&mut requests, &text(&[(1, 12)]));
            let prompt = text(parts);
            let id = requests.start(prompt.len(), 0);
            let expected = [full, sliding].map(Vec::from_iter);
            let load = |tiles: &[Tile], missing: &[Vec<usize>; 2]| {
                assert_eq!((tiles.len(), missing), (12, &expected), "{parts:?}");
                true
            };
            assert!(requests.restore(id, &prompt, stored, load));
            assert_eq!(requests.text(id).tokens, prompt[..read * PROMPT_TILE]);
        }
    }

    #[test]
    fn the_sliding_layers_lose_a_tile_that_only_the_full_ones_get_from_the_disk() {
        let mut requests = forgetful();
        run(&mut requests, &[1; 100]);
        let id = requests.start(768, 0);
        let load = |_: &[Tile], missing: &[Vec<usize>; 2]| {
            assert_eq!(*missing, [1..12, 10..12].map(Vec::from_iter));
            true
        };
        assert!(requests.restore(id, &[1; 768], 12, load));
        requests.finish(id, true, Instant::now());
        // They only had the start of the second tile.
        assert_eq!(run(&mut requests, &text(&[(1, 2), (2, 1)])), 64);
    }

    #[test]
    fn nobody_goes_on_with_what_did_not_come_from_the_disk() {
        let mut requests = forgetful();
        run(&mut requests, &text(&[(1, 12)]));
        let prompt = text(&[(1, 8), (2, 4)]);
        for (stored, loaded, read) in [(8, false, 0), (0, true, 0), (8, true, 512)] {
            let id = requests.start(prompt.len(), 0);
            assert_eq!(requests.restore(id, &prompt, stored, |_, _| loaded), loaded);
            assert_eq!(requests.text(id).tokens.len(), read);
            requests.finish(id, true, Instant::now());
        }
    }

    #[test]
    fn a_request_that_waits_keeps_what_it_needs() {
        let mut requests = forgetful();
        let [waits, other] = [(); 2].map(|()| requests.start(1000, 0));
        read(&mut requests, waits, &text(&[(1, 4)]));
        let window = |requests: &Requests| Vec::from(&requests.table(waits)[2..]);
        let before = window(&requests);
        read(&mut requests, other, &text(&[(2, 10)]));
        assert_eq!(window(&requests), before);
        let mut tiles = [before, Vec::from(&requests.table(other)[8..])].concat();
        tiles.sort_by_key(|tile| tile[SLIDING]);
        tiles.dedup_by_key(|tile| tile[SLIDING]);
        assert_eq!(tiles.len(), 4);
    }

    #[test]
    fn a_text_replaces_those_that_it_contains() {
        let mut requests = Requests::new(10);
        for tiles in [2, 3, 3, 5] {
            run(&mut requests, &text(&[(1, tiles)]));
        }
        for tokens in [330, 350] {
            run(&mut requests, &vec![1; tokens]);
        }
        assert_eq!(requests.idle.len(), 1);
    }

    #[test]
    fn a_request_goes_on_where_a_text_ended() {
        let mut requests = Requests::new(10);
        let chat = Vec::from_iter(0..500);
        for (end, cached) in [(100, 0), (101, 100), (300, 101), (400, 300)] {
            assert_eq!(run(&mut requests, &chat[..end]), cached);
        }
        // This one differs inside the last tile and overwrites its end.
        let other = [&chat[..390], &[7; 60]].concat();
        assert_eq!(run(&mut requests, &other), 390);
        assert_eq!(run(&mut requests, &chat), 384);
    }

    #[test]
    fn only_one_request_goes_on_inside_a_tile() {
        let chat = Vec::from_iter(0..200);
        for rests in [false, true] {
            let mut requests = Requests::new(20);
            if rests {
                requests.start(0, 0);
            }
            run(&mut requests, &chat[..100]);
            assert_eq!(requests.resting.len(), usize::from(rests));
            let ids = [150, 200].map(|end| {
                let id = requests.start(end, 0);
                assert!(requests.extend(id, &chat[..end], 0));
                id
            });
            let [first, second] = ids.map(|id| requests.text(id));
            assert_eq!([first.tokens.len(), second.tokens.len()], [100, 64]);
            assert_eq!(first.tiles[0], second.tiles[0]);
            assert_ne!(first.tiles[1], second.tiles[1]);
        }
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
        let now = Instant::now();
        let mut requests = Requests::new(20);
        let longer = text(&[(1, 4), (2, 6)]);
        for _ in 0..2 {
            assert_eq!(run(&mut requests, &text(&[(1, 5)])), 0);
            let id = requests.start(longer.len(), 0);
            assert!(requests.extend(id, &longer, longer.len()));
            assert_eq!(requests.text(id).tokens, longer[..256]);
            // This text rests when the other request fails.
            assert_eq!(run(&mut requests, &text(&[(3, 5)])), 0);
            requests.finish(id, false, now);
        }
    }

    #[test]
    fn a_request_goes_next_later_the_more_it_has_to_read() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        assert_eq!(requests.next(now), None);
        let long = requests.start(10_000, 10);
        assert_eq!(requests.next(now), Some(long));
        requests.advance(long, &[1; 1000], STEP);
        let short = requests.start(100, 10);
        for turns in [9, 8, 7] {
            for _ in 0..turns {
                assert_eq!(requests.next(now), Some(short));
                requests.advance(short, &[1], STEP);
            }
            assert_eq!(requests.next(now), Some(long));
            requests.advance(long, &[1; 1000], STEP);
        }
        requests.finish(short, true, now);
        assert_eq!(requests.next(now), Some(long));
    }

    #[test]
    fn a_new_request_goes_before_one_that_has_read_its_prompt() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let reply = requests.start(100, 10);
        requests.advance(reply, &[1; 100], STEP);
        let new = requests.start(100, 10);
        assert_eq!(requests.next(now), Some(new));
    }

    #[test]
    fn a_long_prompt_goes_on_however_many_short_requests_come() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let long = requests.start(10_000, 10);
        for _ in 0..8 {
            requests.start(100, 10);
        }
        let mut turns = 0;
        while requests.text(long).tokens.len() < 10_000 {
            let next = requests.next(now).unwrap();
            requests.advance(next, &[1; 1000], STEP);
            if next != long {
                requests.finish(next, true, now);
                requests.start(100, 10);
            }
            turns += 1;
            assert!(turns < 150);
        }
    }

    #[test]
    fn a_reply_gets_its_share_after_a_long_prompt() {
        let now = Instant::now();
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
                let next = requests.next(now).unwrap();
                requests.advance(next, &[1], 80 * STEP);
                turns += i32::from(next == reply);
            }
            assert!(share.contains(&turns), "{turns}");
        }
    }

    #[test]
    fn replies_that_are_ready_go_on_together() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let [first, second, third] = replies(&mut requests);
        let prompt = requests.start(100, 10);
        requests.advance(prompt, &[1; 50], STEP);
        assert_eq!(gather(&mut requests, 8, now), [third, second, first]);
    }

    #[test]
    fn a_pass_takes_the_replies_that_are_due_first() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let ids: [u64; 5] = replies(&mut requests);
        for pass in [[4, 3], [2, 1], [0, 4], [3, 2], [1, 0], [4, 3]] {
            let pass = pass.map(|index| ids[index]);
            assert_eq!(gather(&mut requests, 2, now), pass);
            deliver(&mut requests, &pass, now);
            pass.iter().for_each(|id| come_back(&mut requests, *id));
        }
        assert_eq!(requests.clock, 6 * STEP);
    }

    #[test]
    fn a_pass_waits_for_the_replies_of_the_last_one_but_not_for_long() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let [first, second] = replies(&mut requests);
        assert_eq!(gather(&mut requests, 8, now), [second, first]);
        // This one comes too late for the pass.
        let [third] = replies(&mut requests);
        assert_eq!(requests.next(now), Some(third));
        assert!(gather(&mut requests, 8, now).is_empty());
        deliver(&mut requests, &[second, first], now);
        come_back(&mut requests, second);
        assert!(gather(&mut requests, 8, now).is_empty());
        assert_eq!(requests.pause(now + PATIENCE / 2), PATIENCE / 2);
        assert_eq!(requests.pause(now + PATIENCE), REST);
        assert_eq!(gather(&mut requests, 8, now + PATIENCE), [third, second]);
    }

    #[test]
    fn a_reply_without_room_does_not_hold_up_the_others() {
        let now = Instant::now();
        let mut requests = Requests::new(20);
        // Both may need twelve tiles.
        let [first, second] = [(); 2].map(|()| requests.start(0, 12 * PROMPT_TILE));
        for (id, end) in [(first, 8 * PROMPT_TILE), (second, 10 * PROMPT_TILE)] {
            assert!(requests.extend(id, &[], end));
            requests.advance(id, &vec![1; end], STEP);
            requests.come_back(id, Some(id));
        }
        assert_eq!(requests.next(now), Some(first));
        assert_eq!(gather(&mut requests, 8, now), [second]);
        assert_eq!(requests.paused(), 1);
        requests.finish(second, true, now);
        assert_eq!(gather(&mut requests, 8, now + REST), [first]);
    }

    #[test]
    fn a_pass_that_fails_leaves_its_replies_nothing() {
        let now = Instant::now();
        let mut requests = Requests::new(1000);
        let [follower, leader] = replies(&mut requests);
        assert_eq!(gather(&mut requests, 8, now), [leader, follower]);
        assert!(requests.writes(follower));
        requests.finish(leader, false, now);
        assert!(!requests.writes(follower));
        assert!(requests.written(follower).is_none());
    }

    #[test]
    fn a_request_waits_for_room_that_others_were_promised() {
        let now = Instant::now();
        let mut requests = Requests::new(20);
        run(&mut requests, &text(&[(1, 12)]));
        // Both may need twelve tiles.
        let [first, second] = [(); 2].map(|()| requests.start(4 * PROMPT_TILE, 8 * PROMPT_TILE));
        assert!(requests.extend(first, &[], 10 * PROMPT_TILE));
        requests.advance(first, &[1; 10 * PROMPT_TILE], STEP);
        assert!(requests.extend(second, &[], 8 * PROMPT_TILE));
        assert_eq!(requests.next(now), Some(second));
        // The first one needs the last two tiles to end.
        assert!(!requests.extend(second, &[], 8 * PROMPT_TILE + 1));
        assert_eq!(requests.text(second).tiles.len(), 8);
        assert_eq!(requests.next(now), Some(first));
        assert!(requests.extend(first, &[], 12 * PROMPT_TILE));
        assert!(!requests.extend(second, &[], 8 * PROMPT_TILE + 1));
        requests.finish(first, true, now);
        assert_eq!(requests.next(now + REST), Some(second));
        assert!(requests.extend(second, &[], 12 * PROMPT_TILE));
    }

    #[test]
    fn a_prompt_gets_all_its_room_or_none() {
        let mut requests = Requests::new(20);
        let prompts = [1, 2].map(|token| text(&[(token, 12)]));
        let [first, second] = prompts
            .each_ref()
            .map(|prompt| requests.start(prompt.len(), 0));
        assert!(requests.extend(first, &prompts[0], 0));
        assert_eq!(requests.text(first).tiles.len(), 12);
        assert!(!requests.extend(second, &prompts[1], 0));
        assert_eq!(requests.text(second).tiles.len(), 0);
    }

    #[test]
    fn a_text_keeps_its_room_while_an_agent_runs_a_tool() {
        let now = Instant::now();
        let mut requests = Requests::new(30);
        let agent = text(&[(1, 12)]);
        let longer = text(&[(1, 12), (3, 2)]);
        let other = text(&[(2, 20)]);
        let first = requests.start(agent.len(), 0);
        assert!(requests.extend(first, &agent, agent.len()));
        requests.advance(first, &agent, STEP);
        let waiting = requests.start(other.len(), 0);
        requests.finish(first, true, now);
        assert!(!requests.extend(waiting, &other, 0));
        assert_eq!(requests.next(now), None);
        let second = requests.start(longer.len(), 0);
        assert_eq!(requests.next(now), Some(second));
        assert!(requests.extend(second, &longer, 0));
        assert_eq!(requests.text(second).tokens, agent);
        requests.advance(second, &longer[agent.len()..], STEP);
        let end = now + REST / 2;
        requests.finish(second, true, end);
        // The text has not rested since its second request.
        assert_eq!(requests.next(now + REST), Some(waiting));
        assert!(!requests.extend(waiting, &other, 0));
        assert_eq!(requests.next(now + REST), None);
        assert_eq!(requests.next(end + REST), Some(waiting));
        assert!(requests.extend(waiting, &other, 0));
    }

    #[test]
    fn texts_keep_their_room_while_the_tools_of_all_agents_run() {
        let now = Instant::now();
        let mut requests = Requests::new(30);
        let agents = [(); 2].map(|()| requests.start(12 * PROMPT_TILE, 0));
        for (token, id) in (1..).zip(agents) {
            assert!(requests.extend(id, &[], 12 * PROMPT_TILE));
            requests.advance(id, &[token; 12 * PROMPT_TILE], STEP);
        }
        for id in agents {
            requests.finish(id, true, now);
        }
        let other = requests.start(7 * PROMPT_TILE, 0);
        assert!(!requests.extend(other, &[], 7 * PROMPT_TILE));
        assert_eq!(requests.next(now + REST), Some(other));
        assert!(requests.extend(other, &[], 7 * PROMPT_TILE));
        // One of them has lost its end, and the rest is still there.
        let texts = [[1; 12 * PROMPT_TILE], [2; 12 * PROMPT_TILE]];
        let cached = texts.map(|text| requests.cached(other, &text, 0).1);
        assert_eq!(cached, [11, 12].map(|tiles| tiles * PROMPT_TILE));
    }

    #[test]
    fn a_request_leaves_a_text_that_rests_as_much_room_as_it_takes() {
        let now = Instant::now();
        for prompt in [640, REPLY] {
            for (missing, possible) in [(0, true), (PROMPT_TILE, false)] {
                let room = REPLY + 2 * prompt - missing;
                let mut requests = Requests::new(room / PROMPT_TILE);
                let agent = requests.start(REPLY, 0);
                let other = requests.start(prompt, REPLY);
                assert!(requests.extend(agent, &[], REPLY));
                requests.advance(agent, &[1; REPLY], STEP);
                requests.finish(agent, true, now);
                assert_eq!(requests.extend(other, &[], prompt), possible, "{room}");
            }
        }
    }

    #[test]
    fn only_one_long_reply_can_count_on_all_the_room() {
        let now = Instant::now();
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
        requests.finish(long[0], true, now);
        assert_eq!(requests.limit(long[1]), 2 * REPLY);
    }

    #[test]
    fn requests_with_the_same_beginning_read_it_once() {
        let now = Instant::now();
        // Apart from each other they would need 99 tiles.
        let mut requests = Requests::new(60);
        let prompts = [5, 6, 7].map(|token| text(&[(1, 24), (token, 8)]));
        for prompt in &prompts {
            requests.start(prompt.len(), 10);
        }
        let mut read = 0;
        while let Some(id) = requests.next(now) {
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
                requests.finish(id, true, now);
            }
        }
        assert_eq!(read, (24 + 3 * 8) * PROMPT_TILE);
    }
}
