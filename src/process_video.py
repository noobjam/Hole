import numpy as np
import time
import os
import multiprocessing
import cv2
from src.camera import CinematicPath
from src.renderer import Renderer
from src.skybox import Skybox # Added import

# Worker function must be top-level for pickling
def render_worker(args):
    """
    Worker process to render a single frame.
    args: (frame_idx, total_frames, M, a, width, height, output_dir)
    """
    i, total_frames, M, a, width, height, output_dir = args
    
    try:
        # Re-instantiate path logic here or pass camera parameters?
        # Re-instantiating Path is cheap.
        path = CinematicPath(M)
        # t=0: Start 60M away, wide view
        path.add_keyframe(t=0, r=60.0*M, theta=np.radians(85), phi=0.0, fov=60.0)
        
        # t=80: Zoom in CLOSE (18M) to show detailed lensing and hot matter
        path.add_keyframe(t=80, r=18.0*M, theta=np.radians(88), phi=np.radians(90), fov=45.0)
        
        # t=160: Orbit close
        path.add_keyframe(t=160, r=18.0*M, theta=np.radians(80), phi=np.radians(180), fov=45.0)
        
        # t=240: Pull back
        path.add_keyframe(t=240, r=40.0*M, theta=np.radians(60), phi=np.radians(280), fov=55.0)
        
        # Get Camera for this frame
        cam = path.get_camera(i, width, height)
        
        # Initialize Renderer
        renderer = Renderer(cam, M=M, a=a, disk_outer=25.0)
        
        # Render
        # Time value for disk rotation
        t_start = time.time()
        
        # Load Skybox
        skybox = Skybox(bg_color=(0.0, 0.0, 0.0), grid_color=(0.0, 0.8, 1.0)) # Cyan Grid
        
        # Render
        img_data = renderer.render(steps=150, dt=1.0, time_val=i*0.5, skybox=skybox) # Golden Settings
        
        # POST-PROCESSING (Bloom & Tone Mapping)
        # img_data is in linear space, with values > 1.0 (HDR)
        
        # 1. Bloom
        # Extract bright parts
        threshold = 1.0
        bright_parts = np.copy(img_data)
        bright_parts[bright_parts < threshold] = 0.0
        
        # Blur bright parts (Gaussian Bloom)
        # Convert to float32 for OpenCV
        bloom = cv2.GaussianBlur(bright_parts.astype(np.float32), (0, 0), sigmaX=5)
        
        # Add bloom to original
        combined = img_data + bloom * 0.8 # 0.8 intensity
        
        # 2. Tone Mapping (ACES approximation)
        mapped = combined / (combined + 1.0)
        
        # Gamma Correction
        gamma = 2.2
        mapped = np.power(mapped, 1.0/gamma)
        
        # Convert to 8-bit [0, 255]
        img = np.clip(mapped * 255, 0, 255).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Save to disk
        filename = os.path.join(output_dir, f"frame_{i:04d}.png")
        cv2.imwrite(filename, img_bgr)
        
        return f"Frame {i} done in {time.time() - t_start:.2f}s"
        
    except Exception as e:
        return f"Frame {i} FAILED: {e}"

def main():
    print("Starting Multi-Core Epic Black Hole Render...")
    
    # Parameters
    M = 1.0
    a = 0.99 
    frames = 240 
    width = 426
    height = 240 # High-speed Cinematic
    
    output_dir = "frames_epic"
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare arguments
    tasks = []
    for i in range(frames):
        tasks.append((i, frames, M, a, width, height, output_dir))
    
    # Run in parallel
    cpu_count = multiprocessing.cpu_count()
    print(f"Using {cpu_count} CPU cores.")
    
    start_time = time.time()
    
    # Chucksize=1 ensures good load balancing if frame times vary
    with multiprocessing.Pool(processes=cpu_count) as pool:
        for result in pool.imap_unordered(render_worker, tasks, chunksize=1):
            print(result)
            
    total_time = time.time() - start_time
    print(f"Render finished in {total_time:.2f}s ({total_time/frames:.2f}s/frame avg)")
    
    # Assemble Video
    print("Assembling video...")
    video_name = "blackhole_enhanced.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_name, fourcc, 24, (width, height))
    
    for i in range(frames):
        fname = os.path.join(output_dir, f"frame_{i:04d}.png")
        if os.path.exists(fname):
            frame = cv2.imread(fname)
            writer.write(frame)
        else:
            print(f"Missing frame {i}")
            
    writer.release()
    print(f"Saved {video_name}")

if __name__ == "__main__":
    main()
