import numpy as np
import matplotlib.pyplot as plt
from src.camera import Camera
from src.renderer import Renderer

def main():
    print("Initializing Black Hole Simulation (Pro Mode)...")
    
    # Physics parameters
    M = 1.0
    
    # Camera setup
    # Position: Spherical (r, theta, phi)
    # View form slightly above the disk to see the rings
    # r=15M, theta=80 degrees (just above 90 which is equator)
    cam_pos = (15.0 * M, np.radians(85.0), 0.0) 
    
    # Lower resolution for fast preview, increase for final
    # HD: 1920x1080.
    # Preview: 640x360
    width = 640
    height = 360
    # width = 320 # Low res for super fast test
    # height = 180
    
    camera = Camera(
        position=cam_pos,
        look_at=(0,0,0),
        fov=45.0,
        resolution=(width, height),
        M=M
    )
    
    renderer = Renderer(camera, M=M, disk_inner=2.6, disk_outer=12.0)
    
    # Render
    # steps=800 should be enough for rays to escape or hit
    image = renderer.render(steps=600, dt=0.5) 
    
    # Save Image
    print("Saving Image to 'blackhole_render.png'...")
    
    # Clip and Gamma Correct
    # Simple tonemapping
    image = np.clip(image, 0.0, 1.0)
    image = np.power(image, 1.0/2.2) # Gamma 2.2
    
    plt.imsave('blackhole_render.png', image)
    print("Done.")

if __name__ == "__main__":
    main()
