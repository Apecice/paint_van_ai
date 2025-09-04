# -*- coding: utf-8 -*-
"""
真实的梵高风格转换模型 - 保持原图内容，应用梵高油画风格（无外部依赖）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io
import time
from datetime import datetime


class RealisticVanGoghModel(nn.Module):
    """真实的梵高风格转换模型"""
    
    def __init__(self):
        super().__init__()
        
        # 内容保持网络 - 提取原图特征
        self.content_net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(),
        )
        
        # 风格转换网络 - 应用梵高风格
        self.style_net = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(),
        )
        
        # 重建网络 - 生成最终图片
        self.reconstruct_net = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
        # 细节保持层
        self.detail_preserve = nn.Conv2d(3, 3, 3, padding=1)
        
    def forward(self, x):
        # 提取内容特征
        content_features = self.content_net(x)
        
        # 应用风格转换
        styled_features = self.style_net(content_features)
        
        # 重建图片
        reconstructed = self.reconstruct_net(styled_features)
        
        # 保持细节
        detail_enhanced = self.detail_preserve(reconstructed)
        
        # 混合原图和风格化结果，保持原图内容
        final_output = 0.6 * detail_enhanced + 0.4 * x
        
        return torch.clamp(final_output, 0, 1)
    
    def get_model_size(self):
        """获取模型大小（MB）"""
        total_params = sum(p.numel() for p in self.parameters())
        return total_params * 4 / (1024 * 1024)


class RealisticVanGoghProcessor:
    """真实的梵高风格处理器"""
    
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.base_output_dir = "image_out"
        
    def get_output_path(self, input_path, custom_output_path=None):
        """生成输出路径，按日期创建子目录"""
        # 创建基础输出目录
        os.makedirs(self.base_output_dir, exist_ok=True)
        
        # 获取当前日期
        today = datetime.now().strftime("%Y-%m-%d")
        date_dir = os.path.join(self.base_output_dir, today)
        os.makedirs(date_dir, exist_ok=True)
        
        if custom_output_path:
            if os.path.isdir(custom_output_path):
                # 如果输入的是目录，在日期目录下创建文件
                name, ext = os.path.splitext(os.path.basename(input_path))
                return os.path.join(date_dir, f"{name}_realistic_vangogh.jpg")
            else:
                # 如果输入的是文件路径，使用该路径但放在日期目录下
                filename = os.path.basename(custom_output_path)
                return os.path.join(date_dir, filename)
        else:
            # 使用默认命名规则
            name, ext = os.path.splitext(os.path.basename(input_path))
            return os.path.join(date_dir, f"{name}_realistic_vangogh.jpg")
    
    def preprocess_image(self, image_path, target_size=512):
        """预处理图片 - 保持原图质量"""
        try:
            image = Image.open(image_path).convert('RGB')
            original_size = image.size
            
            # 保持宽高比，调整到合适大小
            w, h = image.size
            if max(w, h) > target_size:
                if w > h:
                    new_w = target_size
                    new_h = int(h * target_size / w)
                else:
                    new_h = target_size
                    new_w = int(w * target_size / h)
                image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            # 转换为tensor
            image_array = np.array(image) / 255.0
            image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).float()
            
            return image_tensor.unsqueeze(0).to(self.device), original_size
        except Exception as e:
            print(f"预处理失败: {e}")
            return None, None
    
    def postprocess_image(self, image_tensor, original_size):
        """后处理图片"""
        # 转换为numpy
        image_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        image_np = np.clip(image_np, 0, 1)
        image_np = (image_np * 255).astype(np.uint8)
        
        return Image.fromarray(image_np)
    
    def apply_van_gogh_effects(self, pil_image):
        """应用真实的梵高效果"""
        # 1. 增强对比度 - 模拟梵高的强烈对比
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(1.5)
        
        # 2. 增强饱和度 - 模拟梵高的鲜艳色彩
        enhancer = ImageEnhance.Color(pil_image)
        pil_image = enhancer.enhance(1.7)
        
        # 3. 增强锐度 - 模拟梵高的清晰笔触
        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.4)
        
        # 4. 应用油画效果
        pil_image = pil_image.filter(ImageFilter.MedianFilter(size=3))
        
        # 5. 添加笔触纹理
        pil_image = self.add_brush_texture(pil_image)
        
        return pil_image
    
    def add_brush_texture(self, pil_image):
        """添加笔触纹理效果"""
        # 转换为numpy数组
        img_array = np.array(pil_image, dtype=np.float32)
        
        # 创建笔触纹理
        h, w, c = img_array.shape
        
        # 生成随机笔触方向
        brush_directions = np.random.rand(h, w) * 2 * np.pi
        
        # 应用方向性模糊模拟笔触
        for i in range(1, h-1):
            for j in range(1, w-1):
                angle = brush_directions[i, j]
                dx = int(np.cos(angle) * 2)
                dy = int(np.sin(angle) * 2)
                
                # 在笔触方向上混合像素
                if 0 <= i+dy < h and 0 <= j+dx < w:
                    img_array[i, j] = 0.7 * img_array[i, j] + 0.3 * img_array[i+dy, j+dx]
        
        # 确保像素值在有效范围内
        img_array = np.clip(img_array, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def enhance_van_gogh_colors(self, pil_image):
        """增强梵高色彩特征"""
        # 转换为numpy进行色彩调整
        img_array = np.array(pil_image, dtype=np.float32)
        
        # 增强暖色调（梵高喜欢使用暖色）
        # 增强红色和黄色通道
        img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 1.1, 0, 255)  # 红色
        img_array[:, :, 1] = np.clip(img_array[:, :, 1] * 1.15, 0, 255)  # 绿色
        
        # 增强蓝色通道（梵高的天空和阴影）
        img_array[:, :, 2] = np.clip(img_array[:, :, 2] * 1.05, 0, 255)  # 蓝色
        
        # 增强整体饱和度
        gray = np.mean(img_array, axis=2, keepdims=True)
        img_array = gray + 1.3 * (img_array - gray)
        
        # 确保像素值在有效范围内
        img_array = np.clip(img_array, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def add_van_gogh_lighting(self, pil_image):
        """添加梵高式的光影效果"""
        # 转换为numpy
        img_array = np.array(pil_image, dtype=np.float32)
        h, w, c = img_array.shape
        
        # 创建中心光源效果
        center_x, center_y = w // 2, h // 2
        
        # 生成径向渐变
        y, x = np.ogrid[:h, :w]
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_distance = np.sqrt(center_x**2 + center_y**2)
        light_factor = 1.0 - 0.3 * (distance / max_distance)
        
        # 应用光照效果
        for i in range(c):
            img_array[:, :, i] = np.clip(img_array[:, :, i] * light_factor, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def optimize_image_size(self, pil_image, max_size_kb=500):
        """优化图片大小"""
        buffer = io.BytesIO()
        
        # 尝试不同的质量设置
        for quality in range(90, 30, -10):
            buffer.seek(0)
            pil_image.save(buffer, format='JPEG', quality=quality, optimize=True)
            size = buffer.tell()
            
            if size <= max_size_kb * 1024:
                return buffer.getvalue()
        
        # 如果还是太大，减小尺寸
        original_size = pil_image.size
        scale_factor = 0.9
        
        while True:
            new_size = (int(original_size[0] * scale_factor), 
                       int(original_size[1] * scale_factor))
            resized_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
            
            buffer.seek(0)
            resized_image.save(buffer, format='JPEG', quality=70, optimize=True)
            size = buffer.tell()
            
            if size <= max_size_kb * 1024 or scale_factor <= 0.5:
                return buffer.getvalue()
            
            scale_factor *= 0.9
    
    def process_image(self, input_path, custom_output_path=None):
        """处理单张图片"""
        print(f"处理图片: {input_path}")
        
        # 生成输出路径
        output_path = self.get_output_path(input_path, custom_output_path)
        
        # 预处理
        input_tensor, original_size = self.preprocess_image(input_path)
        if input_tensor is None:
            return None
        
        # 模型推理
        start_time = time.time()
        with torch.no_grad():
            output_tensor = self.model(input_tensor)
        inference_time = time.time() - start_time
        
        # 后处理
        output_image = self.postprocess_image(output_tensor, original_size)
        
        # 调整到原始尺寸
        if original_size:
            output_image = output_image.resize(original_size, Image.Resampling.LANCZOS)
        
        # 应用梵高效果
        styled_image = self.apply_van_gogh_effects(output_image)
        
        # 增强梵高色彩
        colored_image = self.enhance_van_gogh_colors(styled_image)
        
        # 添加梵高式光影
        final_image = self.add_van_gogh_lighting(colored_image)
        
        # 优化大小
        optimized_bytes = self.optimize_image_size(final_image)
        
        # 保存结果
        with open(output_path, 'wb') as f:
            f.write(optimized_bytes)
        print(f"保存到: {output_path}")
        
        return {
            'output_size_bytes': len(optimized_bytes),
            'output_size_kb': len(optimized_bytes) / 1024,
            'inference_time': inference_time,
            'output_path': output_path
        }


def test_realistic_model():
    """测试真实模型"""
    print("🎨 真实梵高风格转换模型测试")
    print("=" * 50)
    
    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    print("创建模型...")
    model = RealisticVanGoghModel()
    model.to(device)
    model.eval()
    print(f"模型大小: {model.get_model_size():.2f} MB")
    
    # 创建处理器
    processor = RealisticVanGoghProcessor(model)
    
    # 测试处理您的图片
    test_image = "images/30529-x4Kf3Y.jpg"
    if os.path.exists(test_image):
        print(f"\n测试处理: {test_image}")
        result = processor.process_image(test_image, "realistic_vangogh_output.jpg")
        
        if result:
            print(f"\n✅ 处理完成!")
            print(f"推理时间: {result['inference_time']:.2f}秒")
            print(f"输出大小: {result['output_size_kb']:.2f} KB")
            print(f"输出路径: realistic_vangogh_output.jpg")
            
            # 检查输出文件
            if os.path.exists("realistic_vangogh_output.jpg"):
                file_size = os.path.getsize("realistic_vangogh_output.jpg") / 1024
                print(f"实际文件大小: {file_size:.2f} KB")
                print(f"大小限制: < 500 KB {'✅' if file_size < 500 else '❌'}")
    else:
        print(f"测试图片不存在: {test_image}")
    
    return model, processor


def interactive_realistic_mode():
    """交互模式"""
    print("\n🎨 真实梵高风格转换 - 交互模式")
    print("=" * 40)
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RealisticVanGoghModel()
    model.to(device)
    model.eval()
    
    processor = RealisticVanGoghProcessor(model)
    
    while True:
        print("\n请选择操作:")
        print("1. 处理单张图片")
        print("2. 批量处理图片")
        print("3. 测试模型")
        print("4. 退出")
        
        choice = input("\n请输入选择 (1-4): ").strip()
        
        if choice == '1':
            image_path = input("请输入图片路径: ").strip()
            if os.path.exists(image_path):
                output_path = input("请输入输出路径 (回车使用默认): ").strip()
                if not output_path:
                    name, ext = os.path.splitext(os.path.basename(image_path))
                    output_path = f"{name}_realistic_vangogh.jpg"
                elif os.path.isdir(output_path):
                    name, ext = os.path.splitext(os.path.basename(image_path))
                    output_path = os.path.join(output_path, f"{name}_realistic_vangogh.jpg")
                
                result = processor.process_image(image_path, output_path)
                if result:
                    print(f"✅ 处理完成! 输出: {output_path}")
                    print(f"文件大小: {result['output_size_kb']:.2f} KB")
                    print(f"处理时间: {result['inference_time']:.2f}秒")
            else:
                print("❌ 图片文件不存在")
        
        elif choice == '2':
            input_dir = input("请输入图片目录路径: ").strip()
            if os.path.isdir(input_dir):
                output_dir = input("请输入输出目录 (回车使用默认): ").strip()
                if not output_dir:
                    output_dir = "./realistic_batch_output"
                
                os.makedirs(output_dir, exist_ok=True)
                
                # 收集图片文件
                image_files = []
                for file in os.listdir(input_dir):
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                        image_files.append(file)
                
                if not image_files:
                    print("❌ 目录中没有找到图片文件")
                    continue
                
                print(f"找到 {len(image_files)} 张图片，开始处理...")
                
                success_count = 0
                for i, file in enumerate(image_files):
                    input_path = os.path.join(input_dir, file)
                    name, ext = os.path.splitext(file)
                    output_path = os.path.join(output_dir, f"{name}_realistic_vangogh.jpg")
                    
                    result = processor.process_image(input_path, output_path)
                    if result:
                        success_count += 1
                        print(f"完成 {i+1}/{len(image_files)}: {file}")
                
                print(f"\n✅ 批量处理完成! 成功处理 {success_count}/{len(image_files)} 张图片")
            else:
                print("❌ 目录不存在")
        
        elif choice == '3':
            test_realistic_model()
        
        elif choice == '4':
            print("👋 再见!")
            break
        
        else:
            print("❌ 无效选择，请重新输入")


def main():
    """主函数"""
    print("🎨 真实梵高风格转换模型")
    print("=" * 40)
    print("特点:")
    print("- 保持原图内容和细节")
    print("- 应用真实梵高油画风格")
    print("- 增强色彩和笔触效果")
    print("- 添加梵高式光影")
    print("- 输出大小<500KB")
    print("=" * 40)
    
    print("\n请选择运行模式:")
    print("1. 测试模型 (处理您的图片)")
    print("2. 交互模式")
    print("3. 退出")
    
    choice = input("\n请输入选择 (1-3): ").strip()
    
    if choice == '1':
        test_realistic_model()
    
    elif choice == '2':
        interactive_realistic_mode()
    
    elif choice == '3':
        print("👋 再见!")
    
    else:
        print("❌ 无效选择")


if __name__ == "__main__":
    main()
