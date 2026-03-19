use petgraph::graph::{NodeIndex, UnGraph};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum NodeData {
    Entity(()),
    Chunk(usize), // Index in knowledge_base
}

pub struct KnowledgeGraph {
    graph: UnGraph<NodeData, ()>,
    entity_map: HashMap<String, NodeIndex>,
    chunk_map: HashMap<usize, NodeIndex>,
}

impl KnowledgeGraph {
    pub fn new() -> Self {
        Self {
            graph: UnGraph::default(),
            entity_map: HashMap::new(),
            chunk_map: HashMap::new(),
        }
    }

    pub fn add_chunk(&mut self, chunk_idx: usize) -> NodeIndex {
        *self
            .chunk_map
            .entry(chunk_idx)
            .or_insert_with(|| self.graph.add_node(NodeData::Chunk(chunk_idx)))
    }

    pub fn add_entity(&mut self, entity: &str) -> NodeIndex {
        let name = entity.to_lowercase();
        *self
            .entity_map
            .entry(name.clone())
            .or_insert_with(|| self.graph.add_node(NodeData::Entity(())))
    }

    pub fn link_chunk_to_entity(&mut self, chunk_idx: usize, entity: &str) {
        let chunk_node = self.add_chunk(chunk_idx);
        let entity_node = self.add_entity(entity);
        self.graph.update_edge(chunk_node, entity_node, ());
    }

    pub fn get_related_chunks(&self, chunk_idx: usize) -> Vec<usize> {
        let mut related = Vec::new();
        if let Some(&chunk_node) = self.chunk_map.get(&chunk_idx) {
            // 1-hop: Chunk -> Entity
            for entity_node in self.graph.neighbors(chunk_node) {
                // 2-hop: Entity -> Other Chunks
                for neighboring_chunk_node in self.graph.neighbors(entity_node) {
                    if let Some(NodeData::Chunk(idx)) =
                        self.graph.node_weight(neighboring_chunk_node)
                    {
                        if *idx != chunk_idx {
                            related.push(*idx);
                        }
                    }
                }
            }
        }
        related.dedup();
        related
    }
}
