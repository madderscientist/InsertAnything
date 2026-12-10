"""侧栏图像面板：空间记忆预测高度的 HTML 渲染"""

import base64
import io

import numpy as np


def grid_panel_html(image, title, legend):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray((image * 255).astype(np.uint8)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return (f'<div style="position:fixed;top:12px;left:12px;z-index:1000;background:rgba(20,20,20,0.85);'
            f'padding:6px;border-radius:6px;color:#eee;font-size:12px;line-height:1.4">{title}<br>'
            f'<img src="data:image/png;base64,{encoded}" style="display:block;image-rendering:pixelated"><br>'
            f'{legend}</div>')


def spatial_height_html(spatial, depth: float, scale: int = 6) -> str:
    if spatial.grid is None:
        return ""
    heights, written = spatial.decoded_surface(0)
    # 白色是普通板面，蓝色是孔，橙色是凸起。浅色变化在毫米级也可见。
    z = heights.float().cpu().numpy()
    down = np.sqrt(np.clip(-z / depth, 0., 1.))
    up = np.clip(z / 0.002, 0., 1.)
    rgb = np.stack((1. - down, 1. - 0.7 * down - 0.5 * up, 1. - up), -1)
    rgb[~written.cpu().numpy()] = 0.28
    image = np.kron(np.flipud(rgb.transpose(1, 0, 2)), np.ones((scale, scale, 1)))
    return grid_panel_html(image, '预测表面高度（X→ Y↑，1 mm/格）',
                           f'灰=未写入　白=板面 0 mm　蓝=−{depth*1000:g} mm　橙=+2 mm')
