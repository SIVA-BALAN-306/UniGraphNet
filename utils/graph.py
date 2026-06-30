import torch

def build_grid_edge_index(H, W):
    edges = []
    for x in range(H):
        for y in range(W):
            idx = x * W + y
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < H and 0 <= ny < W:
                    nidx = nx * W + ny
                    edges.append([idx, nidx])
    return torch.tensor(edges, dtype=torch.long).t()
