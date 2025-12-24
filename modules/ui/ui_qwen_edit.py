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
    from nodes import VAEDecode, VAEEncode, EmptyLatentImage, KSampler, SetLatentNoiseMask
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
                # Gradio 5+ uses ImageEditor for sketching/inpainting
                input_image = gr.ImageEditor(label="Input Image", type="pil", height=600)
                result = gr.Image(label="Output Image", type="pil", height=600, show_label=True)
            
            with gr.Row():
                prompt = gr.Text(
                    label="Prompt",
                    placeholder="Describe the edit...",
                    lines=1,
                    max_lines=1,
                )
                
            with gr.Row():
                with gr.Row():
                 negative_prompt = gr.Text(
                    label="Negative Prompt",
                    placeholder="Describe what NOT to generate...",
                    lines=1,
                    max_lines=1,
                    value="bad quality, blurry, ugly, deformed",
                    interactive=True
                )

            with gr.Row():
                run_button = gr.Button("Edit!", variant="primary")

            with gr.Accordion("Advanced Settings", open=False):
                with gr.Row():
                    seed = gr.Number(label="Seed", value=42, precision=0)
                    randomize_seed = gr.Checkbox(label="Randomize seed", value=False)
                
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
            image_input, # Accepts dict from ImageEditor
            prompt,
            negative_prompt, 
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
            
            # Extract Image and Mask from ImageEditor output
            # Gradio 5 ImageEditor returns: {'background': PIL, 'layers': [PIL], 'composite': PIL}
            if isinstance(image_input, dict):
                image = image_input.get('background')
                
                # Check for layers (masks)
                layers = image_input.get('layers', [])
                mask = None
                if layers and len(layers) > 0:
                    # Use the first layer as mask
                    # Layers are usually RGBA, alpha channel or non-transparent pixels indicate mask
                    mask_layer = layers[0]
                    # Check if layer is not empty/fully transparent
                    if mask_layer:
                        # Convert to grayscale to check for content
                        if mask_layer.getbbox(): # Returns None if image is empty
                            mask = mask_layer
            else:
                # Fallback or direct image
                image = image_input
                mask = None

            # Use image directly (it's a single PIL image now)
            pil_images = [image] if image is not None else []
            pil_masks = [mask] if mask is not None else []

            if len(pil_images) == 0:
                print("ERROR: No input image provided")
                return None, seed
            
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
                    
                    # Ensure RGB (remove alpha channel if present)
                    input_image_pil = input_image_pil.convert("RGB")
                    
                    # Calculate megapixels based on default (can be made configurable)
                    # We start with original dimensions
                    width, height = input_image_pil.size
                    megapixels = (width * height) / (1024 * 1024)
                    
                    # Convert PIL to tensor
                    input_image_np = np.array(input_image_pil).astype(np.float32) / 255.0
                    input_image_tensor = torch.from_numpy(input_image_np)[None,]
                    
                    # Scale image if needed
                    # We always scale the reference image for text encoding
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
                    
                    # Qwen VL requires dimensions to be multiples of 28 (14*2)
                    # VAE requires dimensions to be multiples of 8
                    # LCM(28, 8) = 56
                    # Resize if not divisible by 56
                    if tensor_height % 56 != 0 or tensor_width % 56 != 0:
                        new_h = (tensor_height // 56) * 56
                        new_w = (tensor_width // 56) * 56
                        if new_h < 56: new_h = 56
                        if new_w < 56: new_w = 56
                        
                        input_image_tensor = torch.nn.functional.interpolate(
                            input_image_tensor.permute(0, 3, 1, 2), # BHWC -> BCHW
                            size=(new_h, new_w), 
                            mode="bicubic", 
                            align_corners=False
                        ).permute(0, 2, 3, 1) # BCHW -> BHWC
                        
                        tensor_height = new_h
                        tensor_width = new_w
                        print(f"Resized image to {tensor_width}x{tensor_height} for Qwen VL & VAE compatibility")
                    
                    # Text encoding with Vision - Use Plus node for proper instruction templates
                    conditions = clean_prompt_cond_caches()
                    conditions["+"]["cache"] = TextEncodeQwenImageEditPlus().execute(
                        clip=pipeline.xl_base_patched.clip,
                        prompt=prompt,
                        vae=pipeline.xl_base_patched.vae,
                        image1=input_image_tensor
                    )[0]
                    
                    # Negative prompt - Pass separate negative prompt
                    conditions["-"]["cache"] = TextEncodeQwenImageEditPlus().execute(
                        clip=pipeline.xl_base_patched.clip,
                        prompt=negative_prompt, # Use the negative prompt from UI
                        vae=pipeline.xl_base_patched.vae,
                        image1=input_image_tensor
                    )[0]
                    
                    # --- Mask / Inpainting Handling ---
                    latent = None
                    
                    if mask is not None:
                        print("Logic: Mask provided -> Using Inpainting (VAEEncode + SetLatentNoiseMask)")
                        
                        # 1. Prepare Mask Tensor
                        # Convert PIL mask to tensor (single channel)
                        mask_np = np.array(mask.convert("L")).astype(np.float32) / 255.0
                        
                        # 2. Resize Mask to Scaled Image Tensor Dimensions first to match image content
                        mask_tensor = torch.from_numpy(mask_np)[None, None, :] # [1, 1, H, W]
                        
                        mask_tensor = torch.nn.functional.interpolate(
                            mask_tensor, 
                            size=(tensor_height, tensor_width), 
                            mode="bilinear", # Use bilinear for initial resize to match image
                            align_corners=False
                        )

                        # 3. Resize Mask to LATENT Dimensions for SetLatentNoiseMask
                        # VAE downscale factor is 8
                        latent_h = tensor_height // 8
                        latent_w = tensor_width // 8
                        
                        mask_tensor = torch.nn.functional.interpolate(
                            mask_tensor,
                            size=(latent_h, latent_w),
                            mode="bicubic", # Downscale smoothly
                            align_corners=False
                        )
                        
                        # SetLatentNoiseMask expects [1, H, W] (no channel dim, or channel=1 implicit)
                        # ComfyUI usually handles [1, H, W] or [1, 1, H, W]. Let's keep 4D to be safe or squeeze? 
                        # Looking at Comfy source, it reshapes to (-1, 1, H, W). So 4D [1, 1, H, W] is perfect.
                        
                        # Binarize/Clamp mask after interpolation to arguably be cleaner, or keep soft for soft inpainting?
                        # Soft inpainting is usually better.
                        mask_tensor = torch.clamp(mask_tensor, 0.0, 1.0) # Clamp
                        
                        # Squeeze to [1, H, W] as generic set_mask usually expects 3D or 4D. 
                        # Let's check SetLatentNoiseMask usage in standard nodes.
                        # It takes 'mask'. In standard python usage it might handle 3D.
                        # Let's just pass the 4D tensor, SetLatentNoiseMask source says:
                        # s["noise_mask"] = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1]))
                        # So any shape that can reshape to that is fine. [1, 1, H, W] is safe.

                        # VAE Encode
                        latent = VAEEncode().encode(
                            vae=pipeline.xl_base_patched.vae,
                            pixels=input_image_tensor
                        )[0]
                        
                        # Set Mask
                        latent = SetLatentNoiseMask().set_mask(
                            samples=latent,
                            mask=mask_tensor
                        )[0]
                        # Scale to tensor_height, tensor_width
                        mask_scaled_4d = torch.nn.functional.interpolate(
                            mask_tensor_4d, size=(tensor_height, tensor_width), mode="bilinear", align_corners=False
                        )
                        mask_scaled = mask_scaled_4d.squeeze(0) # [1, H, W] back to 3D for node
                        
                        # 3. Encode Original Image to Latent
                        # VAEEncode needs [B, H, W, C] image
                        # input_image_tensor is already [1, H, W, 3] and scaled
                        latent_encoded = VAEEncode().encode(
                            vae=pipeline.xl_base_patched.vae,
                            pixels=input_image_tensor
                        )[0]
                        
                        # 4. Apply Mask to Latent
                        # SetLatentNoiseMask takes {'samples': ...} and mask
                        latent = SetLatentNoiseMask().set_mask(
                            samples=latent_encoded,
                            mask=mask_scaled
                        )[0]
                        
                        # Denoise should be < 1.0 for inpainting usually? 
                        # Actually for Qwen edit with mask, we want full generation in masked area.
                        # Standard inpaint workflow uses denoise=1.0 on masked area.
                        
                    else:
                        print("Logic: No mask provided -> Using Full Edit (EmptyLatentImage)")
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
                        denoise=1.0 # Denoise 1.0 is standard for full generation or full inpaint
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
                negative_prompt, # Added to match infer signature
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
