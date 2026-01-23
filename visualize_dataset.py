import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import argparse
import gymnasium
import ogbench.locomaze

def plot_trajectories(dataset_path, env_name='antmaze-large-v0'):
    print(f"Loading dataset from {dataset_path}...")
    data = np.load(dataset_path)
    
    # Extract data
    qpos = data['qpos']
    terminals = data['terminals']
    
    # 1. Instantiate environment to get the maze map
    # We do this to get accurate walls and dimensions
    print(f"Instantiating {env_name} to fetch map layout...")
    # Prevent rendering/GL issues by not calling render
    env = gymnasium.make(env_name)
    maze_map = env.unwrapped.maze_map
    maze_unit = env.unwrapped._maze_unit
    offset_x = env.unwrapped._offset_x
    offset_y = env.unwrapped._offset_y
    
    # 2. Process Map for Plotting
    rows, cols = maze_map.shape
    # Calculate real-world coordinates boundaries
    # Cell (i, j) corresponds to:
    # x = j * using - offset_x
    # y = i * unit - offset_y
    # This is the CENTER. The walls are blocks around it.
    # Actually, let's verify logic in maze.py update_tree:
    # pos = f'{j * unit - offset_x} {i * unit - offset_y} ...'
    # size = f'{unit / 2} {unit / 2} ...' inside WorldBody.
    # So the block (i, j) spans [x - unit/2, x + unit/2]
    
    wall_patches = []
    
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    
    # Plot Walls
    print("Plotting walls...")
    for i in range(rows):
        for j in range(cols):
            if maze_map[i, j] == 1:
                # Wall center
                cx = j * maze_unit - offset_x
                cy = i * maze_unit - offset_y
                
                # Draw square
                square = plt.Rectangle(
                    (cx - maze_unit/2, cy - maze_unit/2), 
                    maze_unit, maze_unit, 
                    color='black', zorder=0
                )
                ax.add_patch(square)
    
    # 3. Process Trajectories
    print("Processing trajectories...")
    # Split into segments.
    # 'terminals' is True at the end of an episode.
    # We want to collect segments: (x_t, y_t) -> (x_t+1, y_t+1)
    # BUT, we must break the line if terminal happens.
    
    x = qpos[:, 0]
    y = qpos[:, 1]
    
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    # We need to remove segments that cross episode boundaries.
    # 'terminals' at index i means step i was terminal.
    # If step i is terminal, the transition from i to i+1 is invalid (teleport to new episode start).
    # 'terminals' length matches qpos length.
    
    valid_mask = ~terminals[:-1]
    # Also data might have 'timeouts' if 'navigate' doesn't terminate.
    # But usually dataset concatenates episodes.
    # If we check large jumps in distance, that's a heuristic.
    # Let's rely on terminals if available, else heuristic.
    # In generate_locomaze, 'terminals' are appended.
    
    valid_segments = segments[valid_mask]
    
    # Create LineCollection
    lc = LineCollection(valid_segments, colors='blue', alpha=0.1, linewidths=1)
    ax.add_collection(lc)
    
    # 4. Set Plot Limits based on map
    # x min: -offset_x - unit/2
    # x max: (cols-1)*unit - offset_x + unit/2
    x_min = -offset_x - maze_unit/2
    x_max = (cols-1)*maze_unit - offset_x + maze_unit/2
    y_min = -offset_y - maze_unit/2
    y_max = (rows-1)*maze_unit - offset_y + maze_unit/2
    
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.axis('equal')  # Ensure aspect ratio is correct
    
    # Add title and boundary line if relevant
    plt.title(f"Dataset Trajectories: {dataset_path}")
    
    # Calculate boundary again to verify
    mid_col = cols // 2
    # Boundary x is between mid_col-1 and mid_col
    # Center(mid_col) = mid_col*4 - 4
    # Boundary = Center(mid_col) - 2 = (mid_col*4 - 4) - 2
    # For Large (9x12): mid_col=6 (cols are 0..11). Center(6) = 24-4=20. Boundary=18.
    boundary_x = (mid_col * maze_unit - offset_x) - (maze_unit / 2)
    
    plt.axvline(boundary_x, color='red', linestyle='--', linewidth=2, label='Boundary')
    
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.legend()
    
    output_file = dataset_path.replace('.npz', '_viz.png')
    plt.savefig(output_file, dpi=150)
    print(f"Saved visualization to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset_path', type=str, help='Path to .npz dataset')
    parser.add_argument('--env', type=str, default='antmaze-large-v0', help='Env name to fetch map info')
    args = parser.parse_args()
    
    plot_trajectories(args.dataset_path, args.env)
