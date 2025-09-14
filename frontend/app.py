import uvicorn
import gradio as gr
import os
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

def create_app():
    with gr.Blocks() as app:
        image_output2 = gr.Image(value='dragon.png', label="Image", show_label=False)
    return app

# Launch the app
if __name__ == "__main__":
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ START GRADIO ...')
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ STARTT WAITING FOR DOCKER ...')
    
    fastapi_app = FastAPI()
    
    # Add CORS middleware - only once, and before mounting
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # You can specify specific origins like ["https://nai9.com"]
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Create Gradio app using your existing function
    gradio_app = create_app()
    
    # Mount Gradio app to FastAPI
    fastapi_app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/")
    
    # Launch the app
    uvicorn.run(
        fastapi_app, 
        host=os.getenv("FRONTEND_IP", "0.0.0.0"), 
        port=int(os.getenv("FRONTEND_PORT", 7860))
    )