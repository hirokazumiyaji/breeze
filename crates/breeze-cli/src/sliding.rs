//! Decides which tiles of the texts the sliding layers keep. They only see the end of a
//! text, so the tiles before it can make room for others.

use std::ops::Range;

use breeze_models::{FULL, SLIDING, SharedCache, Tile};

use crate::generate::PROMPT_TILE;

pub(crate) struct Sliding {
    /// How many tokens these layers see.
    window: usize,
    /// Where they have each tile of the full layers.
    places: Vec<Option<u32>>,
    /// The higher the number, the later a text has needed the tile.
    used: Vec<u64>,
    clock: u64,
    free: Vec<u32>,
}

impl Sliding {
    pub(crate) fn new(cache: &SharedCache) -> Self {
        let tiles = cache.tiles[FULL];
        let places = cache.tiles[SLIDING];
        Self {
            // With a place for every tile they never lose one, so they can keep whole texts.
            window: if places < tiles {
                cache.window
            } else {
                usize::MAX
            },
            places: vec![None; tiles],
            used: vec![0; tiles],
            clock: 0,
            free: (0..places as u32).collect(),
        }
    }

    /// The tiles of a text that these layers need to go on after `end` tokens.
    pub(crate) fn window(&self, end: usize) -> Range<usize> {
        (end + 1).saturating_sub(self.window) / PROMPT_TILE..end.div_ceil(PROMPT_TILE)
    }

    /// The last place up to `end` where a text can go on if these layers can have the tiles
    /// for which the function returns true.
    pub(crate) fn reach(&self, mut end: usize, has: impl Fn(usize) -> bool) -> usize {
        while let Some(lost) = self.window(end).rev().find(|index| !has(*index)) {
            end = lost * PROMPT_TILE;
        }
        end
    }

    pub(crate) fn has(&self, tile: u32) -> bool {
        self.places[tile as usize].is_some()
    }

    /// Where the KV cache has a tile. The model never looks at one without a place.
    pub(crate) fn locate(&self, tile: u32) -> Tile {
        [tile, self.places[tile as usize].unwrap_or_default()]
    }

    /// Gives each of these tiles a place. Those that no text has needed for the longest time
    /// lose theirs, but none of the `needed` ones.
    pub(crate) fn keep(&mut self, tiles: &[u32], needed: &[bool]) {
        for tile in tiles {
            self.clock += 1;
            self.used[*tile as usize] = self.clock;
        }
        for tile in tiles {
            if !self.has(*tile) {
                let place = self.free.pop().or_else(|| self.take(needed));
                self.places[*tile as usize] = place;
                assert!(place.is_some(), "all requests have room for what they need");
            }
        }
    }

    fn take(&mut self, needed: &[bool]) -> Option<u32> {
        let tiles = 0..self.places.len();
        let others = tiles.filter(|tile| self.places[*tile].is_some() && !needed[*tile]);
        let oldest = others.min_by_key(|tile| self.used[*tile])?;
        self.places[oldest].take()
    }

    /// Takes the place of a tile that is about to get other tokens.
    pub(crate) fn clear(&mut self, tile: u32) {
        self.free.extend(self.places[tile as usize].take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: [bool; 10] = [false; 10];

    /// Ten tiles, five of which have a place. These layers see 128 tokens.
    fn sliding() -> Sliding {
        Sliding::new(&SharedCache {
            tiles: [10, 5],
            window: 128,
        })
    }

    fn kept(sliding: &Sliding) -> Vec<u32> {
        (0..10).filter(|tile| sliding.has(*tile)).collect()
    }

    #[test]
    fn the_window_has_what_the_next_token_sees() {
        let sliding = sliding();
        for (end, window) in [
            (0, 0..0),
            (1, 0..1),
            (128, 0..2),
            (190, 0..3),
            // The token at 191 sees those from 64 on.
            (191, 1..3),
            (192, 1..3),
            (193, 1..4),
        ] {
            assert_eq!(sliding.window(end), window, "{end}");
        }
    }

    #[test]
    fn whole_texts_stay_if_every_tile_has_a_place() {
        let sliding = Sliding::new(&SharedCache {
            tiles: [10, 10],
            window: 128,
        });
        assert_eq!(sliding.window(600), 0..10);
    }

    #[test]
    fn a_text_goes_on_after_the_last_complete_window() {
        let sliding = sliding();
        for (lost, end, place) in [
            (&[][..], 600, 600),
            (&[9], 600, 576),
            (&[7], 600, 448),
            (&[6], 600, 600),
            (&[7, 5], 600, 320),
            (&[7, 5, 4, 2], 600, 128),
            (&[1], 100, 64),
            (&[0], 100, 0),
        ] {
            let reached = sliding.reach(end, |index| !lost.contains(&index));
            assert_eq!(reached, place, "{lost:?}");
        }
    }

    #[test]
    fn the_least_recently_used_tiles_lose_their_place() {
        let mut sliding = sliding();
        sliding.keep(&[0, 1, 2, 3, 4], &NONE);
        let place = sliding.locate(1);
        sliding.keep(&[0, 1], &NONE);
        sliding.keep(&[5, 6], &NONE);
        assert_eq!(kept(&sliding), [0, 1, 4, 5, 6]);
        assert_eq!(sliding.locate(1), place);
        let mut places = [0, 1, 4, 5, 6].map(|tile| sliding.locate(tile)[SLIDING]);
        places.sort();
        assert_eq!(places, [0, 1, 2, 3, 4]);
        // Nobody may take what a request needs.
        let mut needed = NONE;
        needed[4] = true;
        sliding.keep(&[7, 8], &needed);
        assert_eq!(kept(&sliding), [4, 5, 6, 7, 8]);
    }

    #[test]
    fn a_tile_with_other_tokens_gets_a_new_place() {
        let mut sliding = sliding();
        sliding.keep(&[0, 1, 2, 3, 4], &NONE);
        sliding.clear(3);
        sliding.clear(9);
        assert_eq!(kept(&sliding), [0, 1, 2, 4]);
        sliding.keep(&[8], &[true; 10]);
        assert_eq!(kept(&sliding), [0, 1, 2, 4, 8]);
    }
}
