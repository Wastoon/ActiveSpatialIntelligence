import numpy as np

def save_point_cloud_to_ply(points, colors, filename):
    """
    保存点云和对应的颜色到 PLY 文件。
    
    Args:
        points: [N, 3] numpy array, 点的 xyz 坐标
        colors: [N, 3] numpy array, 点的 RGB 颜色 (0-255)
        filename: 保存的 ply 文件路径
    """
    # 过滤掉无效点 (例如深度为 0 或 NaN)
    valid_mask = np.isfinite(points).all(axis=-1)
    # 对于深度图生成的点云，通常过滤掉 z <= 0 的点
    valid_mask = valid_mask & (points[:, 2] > 0)
    
    points = points[valid_mask]
    colors = colors[valid_mask]
    
    num_points = points.shape[0]
    
    with open(filename, 'w') as f:
        # PLY header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {num_points}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        
        # 写入点数据
        for i in range(num_points):
            p = points[i]
            c = colors[i]
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
