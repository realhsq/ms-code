import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random

# 定义小球的参数
def init_balls(num_red, num_blue, radius, width, height, speed):
    balls = []
    # 使用RGB定义红色和蓝色
    red_color = (225/255, 127/255, 161/255)  # 红色
    blue_color = (78/255, 149/255, 217/255)  # 蓝色
    colors = [red_color] * num_red + [blue_color] * num_blue
    
    for color in colors:
        while True:
            x = random.uniform(radius, width - radius)
            y = random.uniform(radius, height - radius)
            # 检查新球与已存在球的位置是否重叠
            if all(np.sqrt((x - other_ball['x'])**2 + (y - other_ball['y'])**2) >= 2 * radius for other_ball in balls):
                angle = random.uniform(0, 2 * np.pi)  # 随机运动角度
                vx = speed * np.cos(angle)
                vy = speed * np.sin(angle)
                balls.append({'x': x, 'y': y, 'vx': vx, 'vy': vy, 'color': color})
                break  # 找到合适的位置后退出循环
                
    return balls

# 更新小球位置
def update_balls(balls, radius, width, height):
    for ball in balls:
        ball['x'] += ball['vx']
        ball['y'] += ball['vy']

        # 检测墙壁碰撞并反弹
        if ball['x'] - radius <= 0 or ball['x'] + radius >= width:
            ball['vx'] *= -1
        if ball['y'] - radius <= 0 or ball['y'] + radius >= height:
            ball['vy'] *= -1

        # 检测小球之间碰撞并反弹
        for other_ball in balls:
            if ball != other_ball:
                dist = np.sqrt((ball['x'] - other_ball['x'])**2 + (ball['y'] - other_ball['y'])**2)
                if dist <= 2 * radius:
                    ball['vx'], other_ball['vx'] = other_ball['vx'], ball['vx']
                    ball['vy'], other_ball['vy'] = other_ball['vy'], ball['vy']

# 创建动画
def create_animation(num_red, num_blue, radius, width, height, speed, frames=100):
    balls = init_balls(num_red, num_blue, radius, width, height, speed)

    fig, ax = plt.subplots()
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_facecolor('white')
    ax.set_aspect('equal')  # 确保圆形在不同宽高下不会变形
    ax.set_xticks([])  # 去除x坐标轴
    ax.set_yticks([])  # 去除y坐标轴
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    circles = [plt.Circle((ball['x'], ball['y']), radius, color=ball['color']) for ball in balls]
    for circle in circles:
        ax.add_patch(circle)

    def animate(frame):
        update_balls(balls, radius, width, height)
        for i, ball in enumerate(balls):
            circles[i].center = (ball['x'], ball['y'])
        return circles

    ani = animation.FuncAnimation(fig, animate, frames=frames, interval=20, blit=True)
    ani.save('moving_balls.gif', writer='imagemagick')

# 使用示例
create_animation(num_red=6, num_blue=14, radius=30, width=692, height=970, speed=6, frames=200)
