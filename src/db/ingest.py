import os
import re
from bs4 import BeautifulSoup
from langchain_community.document_loaders import RecursiveUrlLoader
from src.config import Config

class WebIngestor:
    def __init__(self):
        self.ingest_cfg = Config.Ingestion
        self.paths_cfg = Config.Paths

    def _clean_html(self, html_content: str) -> str:
        soup = BeautifulSoup(html_content, "html.parser")
        
        for script in soup(["script", "style", "nav", "footer"]):
            script.extract()
            
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        clean_text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return clean_text

    def load_site(self, urls: list):
        all_docs = []
        depth = self.ingest_cfg.MAX_DEPTH
        
        for url in urls:
            print(f"Scraping chain starting at: {url}")
            
            loader = RecursiveUrlLoader(
                url=url,
                max_depth=depth,
                extractor=self._clean_html,
                prevent_outside=True
            )
            
            docs = loader.load()
            print(f"Found {len(docs)} pages from this link.")
            all_docs.extend(docs)
            
        unique_docs = {doc.metadata['source']: doc for doc in all_docs}
        print(f"Total unique pages found: {len(unique_docs)}")
        return list(unique_docs.values())

    def save_raw_data(self, docs):
        raw_path = self.paths_cfg.RAW_DATA_DIR
        
        print(f"Saving raw files to: {raw_path}")
        
        for i, doc in enumerate(docs):
            source_url = doc.metadata.get('source', f'unknown_{i}')
            safe_name = re.sub(r'[^a-zA-Z0-9]', '_', source_url)
            safe_name = safe_name[-50:] if len(safe_name) > 50 else safe_name
            
            file_path = os.path.join(raw_path, f"{safe_name}.txt")
            
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"Source: {source_url}\n")
                f.write("-" * 40 + "\n")
                f.write(doc.page_content)
                
        print(f"Saved {len(docs)} files.")

if __name__ == "__main__":
    Config.initialize()
    ingestor = WebIngestor()
    docs = ingestor.load_site(Config.Ingestion.TARGET_URLS)
    ingestor.save_raw_data(docs)