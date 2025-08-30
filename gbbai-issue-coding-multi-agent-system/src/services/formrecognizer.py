from azure.ai.documentintelligence.aio import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
import logging

async def process_pdf_with_ocr(doc_client, blob_content, blob_name):
    """Process PDF file using Document Intelligence OCR"""
    try:
        logging.info(f"Processing PDF with OCR: {blob_name}")
        
        # Analyze the PDF document using binary data
        poller = await doc_client.begin_analyze_document(
            "prebuilt-layout",
            body=blob_content,
            content_type="application/octet-stream",
            output_content_format="markdown"
        )
        
        logging.info(f"Document Intelligence OCR job started for: {blob_name}")
        result = await poller.result()
        logging.info(f"Document Intelligence OCR analysis completed for: {blob_name}")
        
        # Process pages and clean content
        all_content = []
        for page in result.pages:
            page_content = []
            for line in page.lines:
                page_content.append(line.content)
            all_content.extend(page_content)
        
        # Join all content as a single text block
        text_content = '\n\n'.join(all_content)

        logging.info(f"PDF OCR processing completed for: {blob_name}, extracted {len(text_content)} characters")
        return {"blob_name": blob_name.split(".")[0], "blob_text_content": text_content}
        
    except Exception as e:
        logging.error(f"Error processing PDF with OCR {blob_name}: {str(e)}")
        raise