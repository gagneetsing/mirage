from typing import List, Dict, Any
from PIL import Image


def process_vision_info(messages: List[Dict[str, Any]]) -> tuple:
    """
    Process vision information from messages.
    
    Args:
        messages: List of message dictionaries containing content with images/videos
        
    Returns:
        tuple: (image_inputs, video_inputs) where:
            - image_inputs: List of PIL Images or None
            - video_inputs: Always None (videos not supported in this implementation)
    """
    image_inputs = []
    
    for message in messages:
        if isinstance(message.get("content"), list):
            for content in message["content"]:
                if content.get("type") == "image":
                    image_path = content.get("image")
                    if isinstance(image_path, str):
                        # Load image from path
                        try:
                            image = Image.open(image_path).convert("RGB")
                            image_inputs.append(image)
                        except Exception as e:
                            print(f"Error loading image from {image_path}: {e}")
                    elif isinstance(image_path, Image.Image):
                        # Already a PIL Image
                        image_inputs.append(image_path)
                    else:
                        # Assume it's already processed
                        image_inputs.append(image_path)
    
    # Return None for videos instead of empty list to avoid processor errors
    return image_inputs if image_inputs else None, None