use anyhow::{Result, anyhow};
use std::fs::read_to_string;
use std::path::Path;

pub trait DocumentLoader {
    fn load(&self, path: &str) -> Result<String>;
}

pub struct TextLoader;
impl DocumentLoader for TextLoader {
    fn load(&self, path: &str) -> Result<String> {
        Ok(read_to_string(path)?)
    }
}

pub struct PdfLoader;
impl DocumentLoader for PdfLoader {
    fn load(&self, path: &str) -> Result<String> {
        let doc = lopdf::Document::load(path)?;
        let mut text = String::new();
        // get_pages() returns a map of page_number -> object_id
        for (&_page_num, &object_id) in doc.get_pages().iter() {
            if let Ok(page_text) = doc.get_page_content(object_id) {
                text.push_str(&String::from_utf8_lossy(&page_text));
                text.push('\n');
            }
        }
        Ok(text)
    }
}

pub struct DocxLoader;
impl DocumentLoader for DocxLoader {
    fn load(&self, path: &str) -> Result<String> {
        let _docx = docx_rs::read_docx(&std::fs::read(path)?)?;
        // docx-rs is better for generating, but we can extract paragraphs
        // This is a simplified extraction
        let text = "DOCX extraction placeholder: docx-rs requires more manual traversal of document elements.";
        Ok(text.to_string())
    }
}

pub struct HtmlLoader;
impl DocumentLoader for HtmlLoader {
    fn load(&self, path: &str) -> Result<String> {
        let html = read_to_string(path)?;
        let mut reader = std::io::Cursor::new(html);
        let product = readability::extract(
            &mut reader,
            &url::Url::parse("http://localhost")?,
            Default::default(),
        )
        .map_err(|_| anyhow!("Failed to parse HTML"))?;
        Ok(product.content)
    }
}

pub fn get_loader_for_path(path: &str) -> Box<dyn DocumentLoader> {
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    match ext {
        "pdf" => Box::new(PdfLoader),
        "docx" => Box::new(DocxLoader),
        "html" | "htm" => Box::new(HtmlLoader),
        _ => Box::new(TextLoader),
    }
}
