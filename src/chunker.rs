use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub content: String,
    pub source: String, // NEW: For Citations
    pub start_index: usize,
    pub end_index: usize,
    pub vector: Option<Vec<f32>>,
}

pub struct Chunker {
    chunk_size: usize,
    chunk_overlap: usize,
    separators: Vec<String>,
}

impl Chunker {
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
        Self {
            chunk_size,
            chunk_overlap,
            // Priority list of where to split
            separators: vec![
                "\n\n".to_string(),
                "\n".to_string(),
                ". ".to_string(),
                " ".to_string(),
                "".to_string(),
            ],
        }
    }

    pub fn chunk_text(&self, text: &str, source: &str) -> Vec<Chunk> {
        self.recursive_split(text, &self.separators, 0, source)
    }

    fn recursive_split(
        &self,
        text: &str,
        separators: &[String],
        offset: usize,
        source: &str,
    ) -> Vec<Chunk> {
        if text.len() <= self.chunk_size || separators.is_empty() {
            return vec![Chunk {
                content: text.to_string(),
                source: source.to_string(),
                start_index: offset,
                end_index: offset + text.len(),
                vector: None,
            }];
        }

        let sep = &separators[0];
        let remaining_seps = &separators[1..];

        // Split the text by the current separator
        let parts: Vec<&str> = if sep.is_empty() {
            text.chars()
                .map(|c| unsafe {
                    std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                        c.encode_utf8(&mut [0; 4]).as_ptr(),
                        c.len_utf8(),
                    ))
                })
                .collect()
        } else {
            text.split(sep).collect()
        };

        let mut chunks = Vec::new();
        let mut current_text = String::new();
        let mut current_offset = offset;

        for part in parts {
            if current_text.len() + part.len() + sep.len() > self.chunk_size
                && !current_text.is_empty()
            {
                // If the current block is big enough, process it
                if current_text.len() > self.chunk_size {
                    // If a single part is still too big, recurse with the next separator
                    chunks.extend(self.recursive_split(
                        &current_text,
                        remaining_seps,
                        current_offset,
                        source,
                    ));
                } else {
                    chunks.push(Chunk {
                        content: current_text.clone(),
                        source: source.to_string(),
                        start_index: current_offset,
                        end_index: current_offset + current_text.len(),
                        vector: None,
                    });
                }

                // Handle overlap: keep the last 'chunk_overlap' characters
                let overlap_start = if current_text.len() > self.chunk_overlap {
                    current_text.len() - self.chunk_overlap
                } else {
                    0
                };
                let overlap_text = current_text[overlap_start..].to_string();

                current_offset += current_text.len() - overlap_text.len();
                current_text = overlap_text;
            }

            if !current_text.is_empty() && !sep.is_empty() {
                current_text.push_str(sep);
            }
            current_text.push_str(part);
        }

        // Add the final remaining text
        if !current_text.is_empty() {
            if current_text.len() > self.chunk_size && !remaining_seps.is_empty() {
                chunks.extend(self.recursive_split(
                    &current_text,
                    remaining_seps,
                    current_offset,
                    source,
                ));
            } else {
                chunks.push(Chunk {
                    content: current_text.clone(),
                    source: source.to_string(),
                    start_index: current_offset,
                    end_index: current_offset + current_text.len(),
                    vector: None,
                });
            }
        }

        chunks
    }
}
