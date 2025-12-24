import gradio as gr
import numpy as np
import random
import torch
from PIL import Image
import shared

# Import ComfyUI nodes needed for Qwen-Image-Edit
try:
    from comfy_extras.nodes_qwen import TextEncodeQwenImageEdit, TextEncodeQwenImageEditPlus
    from comfy_extras.nodes_post_processing import ImageScaleToTotalPixels
    from nodes import VAEDecode, EmptyLatentImage, KSampler
    from modules.pipeline_utils import clean_prompt_cond_caches
    HAS_QWEN_NODES = True
except Exception as e:
    print(f"WARNING: Qwen-Image-Edit nodes not found: {e}")
    HAS_QWEN_NODES = False

def create_qwen_edit():
    """Create the Qwen Image Edit tab interface - copied from original app.py"""
    
    MAX_SEED = np.iinfo(np.int32).max
    
    css = """
    #col-container {
        margin: 0 auto;
        max-width: 1024px;
    }
    #edit_text{margin-top: -62px !important}
    """
    
    with gr.Blocks(css=css) as app:
        with gr.Column(elem_id="col-container"):
            gr.Markdown("[Qwen-Image-Edit](https://github.com/QwenLM/Qwen-Image) integration for RuinedFooocus")
            
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(label="Input Image", show_label=False, type="pil", interactive=True)
                
                # Output also as Image for better single-image view
                result = gr.Image(label="Result", show_label=False, type="pil", interactive=False)
            
            with gr.Row():
                prompt = gr.Text(
                    label="Prompt",
                    show_label=False,
                    placeholder="describe the edit instruction",
                    container=False,
                )
                run_button = gr.Button("Edit!", variant="primary")

            with gr.Accordion("Advanced Settings", open=False):
                seed = gr.Slider(
                    label="Seed",
                    minimum=0,
                    maximum=MAX_SEED,
                    step=1,
                    value=0,
                )

                randomize_seed = gr.Checkbox(label="Randomize seed", value=True)

                with gr.Row():
                    true_guidance_scale = gr.Slider(
                        label="True guidance scale",
                        minimum=1.0,
                        maximum=10.0,
                        step=0.1,
                        value=4.0
                    )

                    num_inference_steps = gr.Slider(
                        label="Number of inference steps",
                        minimum=1,
                        maximum=50,
                        step=1,
                        value=40,
                    )
                
                with gr.Row():
                    sampler_name = gr.Dropdown(
                        label="Sampler",
                        choices=["euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral", 
                                 "lcm", "dpmpp_2m", "dpmpp_sde", "dpmpp_2m_sde", "dpmpp_3m_sde"],
                        value="euler",
                    )
                    
                    scheduler = gr.Dropdown(
                        label="Scheduler",
                        choices=["normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform"],
                        value="simple",
                    )
        
        def infer(
            image, # Changed from images to image
            prompt,
            seed=42,
            randomize_seed=False,
            true_guidance_scale=1.0,
            num_inference_steps=50,
            sampler_name="euler",
            scheduler="simple",
        ):
            """
            Generates an edited image using Qwen-Image-Edit.
            """
            if randomize_seed:
                seed = random.randint(0, MAX_SEED)
            
            # Use image directly (it's a single PIL image now)
            pil_images = [image] if image is not None else []

            if len(pil_images) == 0:
                print("ERROR: No input image provided")
                return [], seed
            
            if not HAS_QWEN_NODES:
                print("ERROR: Qwen-Image-Edit nodes not available")
                return [], seed
            
            # Check if pipeline exists, if not create one
            if shared.state.get("pipeline") is None:
                print("No pipeline loaded, creating SDXL pipeline...")
                import modules.sdxl_pipeline as sdxl_pipeline
                shared.state["pipeline"] = sdxl_pipeline.pipeline()
            
            pipeline = shared.state["pipeline"]
            
            # Check if it's a Qwen-Image model by checking the model type
            try:
                from comfy.model_base import QwenImage
                is_qwen_model = isinstance(pipeline.xl_base.unet.model, QwenImage) if hasattr(pipeline, 'xl_base') else False
            except:
                is_qwen_model = False
            
            # If not Qwen model, try to auto-load one
            if not is_qwen_model:
                print("Current model is not Qwen-Image-Edit, searching for Qwen model...")
                
                # Search for Qwen-Image models
                qwen_models = []
                if hasattr(shared, 'models'):
                    all_models = shared.models.get_names("checkpoints")
                    qwen_models = [m for m in all_models if 'qwen' in m.lower() and ('image' in m.lower() or 'edit' in m.lower())]
                
                if len(qwen_models) == 0:
                    print(f"ERROR: No Qwen-Image-Edit models found! Please add a Qwen-Image GGUF model to your checkpoints folder")
                    print(f"Current model type: {type(pipeline.xl_base.unet.model).__name__ if hasattr(pipeline, 'xl_base') else 'Unknown'}")
                    return [], seed
                
                # Load the first Qwen model found
                qwen_model_name = qwen_models[0]
                print(f"Auto-loading Qwen model: {qwen_model_name}")
                
                try:
                    pipeline.load_base_model(qwen_model_name)
                    print(f"✅ Model configuration loaded: {qwen_model_name}")
                    print(f"⚠️ UNet will be loaded into VRAM on first sample...")
                except Exception as e:
                    print(f"ERROR loading Qwen model: {e}")
                    import traceback
                    traceback.print_exc()
                    return [], seed

            print(f"Calling Qwen-Image-Edit with prompt: '{prompt}'")
            print(f"Seed: {seed}, Steps: {num_inference_steps}, Guidance: {true_guidance_scale}")
            
            # Enable inference mode to avoid gradient issues with VAE and other components
            with torch.inference_mode():
                try:
                    # Get the input image
                    # input_image_pil is already a PIL image from gr.Image
                    input_image_pil = image
                    
                    if input_image_pil is None:
                         print("ERROR: No input image provided")
                         return None, seed
                    
                    # Calculate megapixels based on default (can be made configurable)
                    # We start with original dimensions
                    width, height = input_image_pil.size
                    megapixels = (width * height) / (1024 * 1024)
                    
                    # Convert PIL to tensor
                    input_image_np = np.array(input_image_pil).astype(np.float32) / 255.0
                    input_image_tensor = torch.from_numpy(input_image_np)[None,]
                    
                    # Scale image if needed
                    input_image_tensor = ImageScaleToTotalPixels().execute(
                        image=input_image_tensor,
                        upscale_method="bicubic",
                        megapixels=megapixels,
                        resolution_steps=1
                    )[0]
                    
                    # Update dimensions to match the scaled tensor
                    # Tensor shape is [batch, height, width, channels]
                    tensor_height = input_image_tensor.shape[1]
                    tensor_width = input_image_tensor.shape[2]
                    
                    # Text encoding with Vision - Use Plus node for proper instruction templates
                    conditions = clean_prompt_cond_caches()
                    conditions["+"]["cache"] = TextEncodeQwenImageEditPlus().execute(
                        clip=pipeline.xl_base_patched.clip,
                        prompt=prompt,
                        vae=pipeline.xl_base_patched.vae,
                        image1=input_image_tensor
                    )[0]
                    
                    # Negative prompt
                    conditions["-"]["cache"] = TextEncodeQwenImageEditPlus().execute(
                        clip=pipeline.xl_base_patched.clip,
                        prompt=" ",
                        vae=pipeline.xl_base_patched.vae,
                        image1=input_image_tensor
                    )[0]
                    
                    # Create empty latent with CORRECT dimensions from scaled tensor
                    latent = EmptyLatentImage().generate(
                        width=tensor_width,
                        height=tensor_height,
                        batch_size=1
                    )[0]
                    
                    # Setup generator for reproducibility
                    torch.manual_seed(seed)
                    
                    # Sample
                    samples = KSampler().sample(
                        model=pipeline.xl_base_patched.unet,
                        seed=seed,
                        steps=num_inference_steps,
                        cfg=true_guidance_scale,
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        positive=conditions["+"]["cache"],
                        negative=conditions["-"]["cache"],
                        latent_image=latent,
                        denoise=1.0
                    )[0]
                    
                    # Decode
                    output_image = VAEDecode().decode(
                        vae=pipeline.xl_base_patched.vae,
                        samples=samples
                    )[0]
                    
                    # Convert tensor to PIL
                    output_np = (output_image[0].cpu().numpy() * 255).astype(np.uint8)
                    output_pil = Image.fromarray(output_np)
                    
                    print("✅ Qwen-Image-Edit processing completed!")
                    return output_pil, seed # Changed return to single PIL image
                    
                except Exception as e:
                    print(f"ERROR during Qwen-Image-Edit processing: {e}")
                    import traceback
                    traceback.print_exc()
                    return None, seed # Return None for gr.Image output

        gr.on(
            triggers=[run_button.click, prompt.submit],
            fn=infer,
            inputs=[
                input_image, # Changed from input_images to input_image
                prompt,
                seed,
                randomize_seed,
                true_guidance_scale,
                num_inference_steps,
                sampler_name,
                scheduler,
            ],
            outputs=[result, seed],
        )
    
    return app
