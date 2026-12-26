// Tokens that follow each other in one text.
struct Run {
    position: u32,
    row: u32,
    count: u32,
    // Where the table of the text starts, which says where the KV cache has each of
    // its tiles.
    tiles: u32,
}

// The rows of one pass. They may belong to several texts.
struct Batch {
    tokens: u32,
    // Partial results of attention.metal.
    splits: u32,
    // How many rows a dispatch has for each run, which may have fewer tokens.
    length: u32,
    @align(16) runs: array<Run, 64>,
}

struct Token {
    exists: bool,
    row: u32,
    position: u32,
    tiles: u32,
}

// The token that a row of a dispatch stands for.
fn find_token(row: u32) -> Token {
    let run = batch.runs[row / batch.length];
    let index = row % batch.length;
    return Token(index < run.count, run.row + index, run.position + index, run.tiles);
}

