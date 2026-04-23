import taichi as ti

# 初始化 Taichi
ti.init(arch=ti.cpu)

# 屏幕分辨率
WIDTH, HEIGHT = 800, 600
image_buffer = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))

# 定义全局材质交互参数
Ka = ti.field(ti.f32, shape=())
Kd = ti.field(ti.f32, shape=())
Ks = ti.field(ti.f32, shape=())
shininess = ti.field(ti.f32, shape=())

@ti.func
def get_normalized(v):
    """向量归一化"""
    return v / v.norm(1e-5)

@ti.func
def get_reflection(incident, normal):
    """计算反射向量"""
    return incident - 2.0 * incident.dot(normal) * normal

# --- 几何体求交模块 ---

@ti.func
def hit_sphere(ray_origin, ray_dir, center, radius):
    """射线与球体相交测试"""
    t_hit = -1.0
    hit_normal = ti.Vector([0.0, 0.0, 0.0])
    
    offset = ray_origin - center
    b = 2.0 * offset.dot(ray_dir)
    c = offset.dot(offset) - radius * radius
    discriminant = b * b - 4.0 * c
    
    if discriminant > 0:
        t_temp = (-b - ti.sqrt(discriminant)) / 2.0
        if t_temp > 0:
            t_hit = t_temp
            hit_pos = ray_origin + ray_dir * t_hit
            hit_normal = get_normalized(hit_pos - center)
            
    return t_hit, hit_normal

@ti.func
def hit_cone(ray_origin, ray_dir, apex, base_y, radius):
    """射线与竖直圆锥相交测试"""
    t_hit = -1.0
    hit_normal = ti.Vector([0.0, 0.0, 0.0])
    
    height = apex.y - base_y
    k = (radius / height) ** 2
    
    # 转换到以顶点为原点的局部坐标系
    local_origin = ray_origin - apex
    
    # 一元二次方程系数
    A = ray_dir.x**2 + ray_dir.z**2 - k * ray_dir.y**2
    B = 2.0 * (local_origin.x * ray_dir.x + local_origin.z * ray_dir.z - k * local_origin.y * ray_dir.y)
    C = local_origin.x**2 + local_origin.z**2 - k * local_origin.y**2
    
    if ti.abs(A) > 1e-5:
        discriminant = B**2 - 4.0 * A * C
        if discriminant > 0:
            t1 = (-B - ti.sqrt(discriminant)) / (2.0 * A)
            t2 = (-B + ti.sqrt(discriminant)) / (2.0 * A)
            
            t_near, t_far = t1, t2
            if t1 > t2:
                t_near, t_far = t_far, t_near
                
            # 验证交点是否在几何体内 [-height, 0]
            y1 = local_origin.y + t_near * ray_dir.y
            if t_near > 0 and -height <= y1 <= 0:
                t_hit = t_near
            else:
                y2 = local_origin.y + t_far * ray_dir.y
                if t_far > 0 and -height <= y2 <= 0:
                    t_hit = t_far
                    
            if t_hit > 0:
                local_p = local_origin + ray_dir * t_hit
                # 圆锥表面法线
                hit_normal = get_normalized(ti.Vector([local_p.x, -k * local_p.y, local_p.z]))
                
    return t_hit, hit_normal

# --- 着色器模块 ---

@ti.func
def compute_phong_shading(p, N, V, obj_color):
    """独立封装的 Phong 着色器计算逻辑"""
    light_pos = ti.Vector([2.0, 3.0, 4.0])
    light_color = ti.Vector([1.0, 1.0, 1.0]) 
    
    L = get_normalized(light_pos - p)
    
    # 1. 环境光 Ambient
    ambient = Ka[None] * light_color * obj_color
    
    # 2. 漫反射 Diffuse
    n_dot_l = ti.max(0.0, N.dot(L))
    diffuse = Kd[None] * n_dot_l * light_color * obj_color
    
    # 3. 镜面高光 Specular
    R = get_normalized(get_reflection(-L, N))
    r_dot_v = ti.max(0.0, R.dot(V))
    specular = Ks[None] * (r_dot_v ** shininess[None]) * light_color 
    
    return ambient + diffuse + specular

# --- 核心渲染管线 ---

@ti.kernel
def render_scene():
    for i, j in image_buffer:
        # 将像素坐标映射到 NDC [-1, 1]
        u = (i - WIDTH / 2.0) / HEIGHT * 2.0
        v = (j - HEIGHT / 2.0) / HEIGHT * 2.0
        
        ray_origin = ti.Vector([0.0, 0.0, 5.0])
        ray_dir = get_normalized(ti.Vector([u, v, -1.0]))

        # Z-Buffer 深度初始化
        closest_t = 1e10
        final_normal = ti.Vector([0.0, 0.0, 0.0])
        final_obj_color = ti.Vector([0.0, 0.0, 0.0])
        
        # 物体 1: 红色球体
        t_sphere, n_sphere = hit_sphere(ray_origin, ray_dir, ti.Vector([-1.2, -0.2, 0.0]), 1.2)
        if 0 < t_sphere < closest_t:
            closest_t = t_sphere
            final_normal = n_sphere
            final_obj_color = ti.Vector([0.8, 0.1, 0.1])
            
        # 物体 2: 紫色圆锥
        t_cone, n_cone = hit_cone(ray_origin, ray_dir, ti.Vector([1.2, 1.2, 0.0]), -1.4, 1.2)
        if 0 < t_cone < closest_t:
            closest_t = t_cone
            final_normal = n_cone
            final_obj_color = ti.Vector([0.6, 0.2, 0.8])

        # 深青色背景
        pixel_color = ti.Vector([0.02, 0.12, 0.16]) 

        # 深度竞争胜出者进行着色
        if closest_t < 1e9:
            hit_point = ray_origin + ray_dir * closest_t
            view_dir = get_normalized(ray_origin - hit_point)
            # 调用封装好的 Shader
            pixel_color = compute_phong_shading(hit_point, final_normal, view_dir, final_obj_color)
                
        # 色彩截断防止溢出
        image_buffer[i, j] = ti.math.clamp(pixel_color, 0.0, 1.0)

def main():
    window = ti.ui.Window("Computer Graphics - Phong Model", (WIDTH, HEIGHT))
    canvas = window.get_canvas()
    gui = window.get_gui()
    
    # 根据实验要求初始化默认值
    Ka[None] = 0.2
    Kd[None] = 0.7
    Ks[None] = 0.5
    shininess[None] = 32.0

    while window.running:
        render_scene()
        canvas.set_image(image_buffer)
        
        # 渲染控制面板
        with gui.sub_window("Shader Parameters", 0.68, 0.05, 0.3, 0.25):
            Ka[None] = gui.slider_float('Ambient (Ka)', Ka[None], 0.0, 1.0)
            Kd[None] = gui.slider_float('Diffuse (Kd)', Kd[None], 0.0, 1.0)
            Ks[None] = gui.slider_float('Specular (Ks)', Ks[None], 0.0, 1.0)
            shininess[None] = gui.slider_float('Shininess (N)', shininess[None], 1.0, 128.0)

        window.show()

if __name__ == '__main__':
    main()