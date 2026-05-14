import gradio as gr
import numpy as np
import open3d as o3d
import plotly.graph_objs as go

def read_pcd_auto(filename):
    xyz = None
    color = None
    try:
        pcd = o3d.io.read_point_cloud(filename)
        if pcd.has_points():
            xyz = np.asarray(pcd.points)
            if pcd.has_colors():
                color = np.asarray(pcd.colors)
                return xyz, color
    except:
        pass

    if xyz is not None:
        z = xyz[:, 2]
        z_norm = (z - z.min()) / (z.ptp() + 1e-6)
        color = z_norm
        return xyz, color
    return None, None

def set_point_style(color, size: int = 1, colorscale: str = "Viridis"):
    marker = dict(size=size)
    if color is None:
        marker["color"] = "blue"
    elif color.ndim == 2 and color.shape[1] == 3:
        marker["color"] = ["rgb({},{},{})".format(int(r*255), int(g*255), int(b*255)) for r,g,b in color]
    elif color.ndim == 1:
        marker["color"] = color
        marker["colorscale"] = colorscale
        # marker["colorbar"] = dict(title="强度/高度")

    return marker

def convert_cloud(pcdfile_org, marker_cb):
    xyz, color = read_pcd_auto(pcdfile_org)
    if xyz is None or xyz.shape[0] == 0:
        raise ValueError("点云读取失败或为空") 

    marker = marker_cb(color)
    return go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                mode='markers',
                marker=marker
            ), xyz

def plot_aabb_lines(aabb_pts, color='green', width=2, name='AABB'):
    """
    自动判断AABB 8点并绘制所有棱，无需点排序，任意输入
    """
    traces = []
    n = aabb_pts.shape[0]
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            # 统计有几个坐标不同
            diff_count = np.sum(np.abs(aabb_pts[i] - aabb_pts[j]) > 1e-8)
            if diff_count == 1:  # 只有1个维度不同，才是AABB邻棱
                edges.append((i, j))
                traces.append(go.Scatter3d(
                    x=[aabb_pts[i, 0], aabb_pts[j, 0]],
                    y=[aabb_pts[i, 1], aabb_pts[j, 1]],
                    z=[aabb_pts[i, 2], aabb_pts[j, 2]],
                    mode='lines',
                    line=dict(color=color, width=width),
                    name=name,
                    showlegend=False
                ))
    # print(f"共找到{len(edges)}条棱，索引为：{edges}")
    return traces

def cloud_to_plotly_figure(pcdfile_org, pcdfile_res, point_size=1):
    traces = []

    try:
        if pcdfile_org:
            s3d, xyz = convert_cloud(pcdfile_org, lambda color: set_point_style(color, point_size, "Plasma"))
            traces.append(s3d)

        if pcdfile_res:
            s3d, xyz = convert_cloud(pcdfile_res, lambda color: set_point_style(color, point_size, "Cividis"))
            traces.append(s3d)
            try:
                # 用open3d求OBB
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(xyz)
                aabb = pcd.get_axis_aligned_bounding_box()
                aabb_pts = np.asarray(aabb.get_box_points())  # 8顶点
                aabb_traces = plot_aabb_lines(aabb_pts, color='black', width=2, name='点云B外接盒')
                traces += aabb_traces
            except Exception as e:
                print("警告：aabb计算失败:", e)

        if len(traces) == 0:
            return go.Figure(layout=dict(title="未上传点云", margin=dict(l=0, r=0, b=0, t=40)))
    except Exception as e:
        return go.Figure(layout=dict(title="点云读取失败或为空", margin=dict(l=0, r=0, b=0, t=40)))


    fig = go.Figure(traces)
    fig.update_layout(scene=dict(aspectmode="data"), margin=dict(l=0, r=0, b=0, t=0))
    return fig

with gr.Blocks() as demo:
    gr.Markdown('### 交互式点云(.pcd/.ply/.xyz) 可按强度/RGB/高度着色')
    pcd_org = gr.File(label="原始点云文件", file_types=[".ply", ".pcd", ".xyz"], type="filepath")
    pcd_res = gr.File(label="结果点云文件", file_types=[".ply", ".pcd", ".xyz"], type="filepath")
    size_slider = gr.Slider(minimum=1, maximum=10, value=1, step=1, label="点大小")
    pcd_plot = gr.Plot(label="点云视图")
    btn = gr.Button("浏览")
    btn.click(fn=cloud_to_plotly_figure, inputs=[pcd_org, pcd_res, size_slider], outputs=pcd_plot)
demo.launch()