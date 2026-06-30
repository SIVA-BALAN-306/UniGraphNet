import torch

def build_grid_edge_index(H, W):
    """
    Build a graph representation of the thermal grid.
    
    Each cell (i, j) in the HxW grid becomes a node in the graph.
    Edges connect each cell to its 4 neighbors (up, down, left, right).
    This adjacency structure lets the GCN learn how heat flows between neighbors.
    
    Returns a PyTorch edge list format: tensor of shape [2, num_edges]
    where each column [u, v] represents a directed edge from node u to node v.
    """
    edges = []
    for x in range(H):
        for y in range(W):
            idx = x * W + y  # Convert (x,y) to flat index
            # Connect to 4 neighbors: up, down, left, right
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < H and 0 <= ny < W:
                    nidx = nx * W + ny  # Neighbor flat index
                    edges.append([idx, nidx])
    return torch.tensor(edges, dtype=torch.long).t()
