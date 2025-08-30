from azure.storage.blob.aio import BlobServiceClient as AsyncBlobServiceClient
import logging


async def process_single_blob_with_download(blob_service_client, container_name, blob_name):
    """Alternative approach: download blob and process as binary data"""
    try:
        logging.info(f"Starting Document Intelligence analysis for: {blob_name} (using blob download)")
        
        # Download the blob content
        container_client = blob_service_client.get_container_client(container_name)
        blob_client = container_client.get_blob_client(blob_name)
        
        logging.info(f"Downloading blob: {blob_name}")
        blob_data = await blob_client.download_blob()
        blob_content = await blob_data.readall()
        
        logging.info(f"Blob downloaded, size: {len(blob_content)} bytes")
        return blob_data, blob_content
    except Exception as e:
        logging.error(f"Error processing blob {blob_name} with download method: {str(e)}")
        logging.error(f"Error type: {type(e).__name__}")
        raise