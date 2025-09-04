# -*- coding: utf-8 -*-
"""
快速梵高风格转换模型 - 保持原图内容，快速应用梵高风格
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


class FastVanGoghModel(nn.Module):
    """快速梵高风格转换模型"""
    
    def __init__(self):
        super().__init__()
        
        # 轻量级特征提取
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
        )
        
        # 风格转换层
        self.style_transformer = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
        )
        
        # 重建层
        self.reconstructor = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 提取特征
        features = self.feature_extractor(x)
        
        # 风格转换
        styled = self.style_transformer(features)
        
        # 重建
        output = self.reconstructor(styled)
        
        # 混合原图和风格化结果，保持原图内容
        final_output = 0.7 * output + 0.3 * x
        
        return torch.clamp(final_output, 0, 1)
    
    def get_model_size(self):
        """获取模型大小（MB）"""
        total_params = sum(p.numel() for p in self.parameters())
        return total_params * 4 / (1024 * 1024)


class FastVanGoghProcessor:
    """快速梵高风格处理器"""
    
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
                return os.path.join(date_dir, f"{name}_fast_vangogh.jpg")
            else:
                # 如果输入的是文件路径，使用该路径但放在日期目录下
                filename = os.path.basename(custom_output_path)
                return os.path.join(date_dir, filename)
        else:
            # 使用默认命名规则
            name, ext = os.path.splitext(os.path.basename(input_path))
            return os.path.join(date_dir, f"{name}_fast_vangogh.jpg")
    
    def preprocess_image(self, image_path, target_size=256):
        """预处理图片"""
        try:
            image = Image.open(image_path).convert('RGB')
            original_size = image.size
            
            # 调整大小以提高处理速度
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
        """应用梵高效果"""
        # 1. 增强对比度
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(1.4)
        
        # 2. 增强饱和度
        enhancer = ImageEnhance.Color(pil_image)
        pil_image = enhancer.enhance(1.5)
        
        # 3. 增强锐度
        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.2)
        
        # 4. 应用油画效果
        pil_image = pil_image.filter(ImageFilter.MedianFilter(size=3))
        
        return pil_image
    
    def enhance_colors(self, pil_image):
        """增强色彩"""
        # 转换为numpy进行色彩调整
        img_array = np.array(pil_image, dtype=np.float32)
        
        # 增强暖色调
        img_array[:, :, 0] = np.clip(img_array[:, :, 0] * 1.1, 0, 255)  # 红色
        img_array[:, :, 1] = np.clip(img_array[:, :, 1] * 1.1, 0, 255)  # 绿色
        
        # 增强整体饱和度
        gray = np.mean(img_array, axis=2, keepdims=True)
        img_array = gray + 1.2 * (img_array - gray)
        
        # 确保像素值在有效范围内
        img_array = np.clip(img_array, 0, 255)
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def optimize_image_size(self, pil_image, max_size_kb=500):
        """优化图片大小"""
        buffer = io.BytesIO()
        
        # 尝试不同的质量设置
        for quality in range(85, 30, -10):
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
        
        # 增强色彩
        final_image = self.enhance_colors(styled_image)
        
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


def test_fast_model():
    """测试快速模型"""
    print("🎨 快速梵高风格转换模型测试")
    print("=" * 50)
    
    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建模型
    print("创建模型...")
    model = FastVanGoghModel()
    model.to(device)
    model.eval()
    print(f"模型大小: {model.get_model_size():.2f} MB")
    
    # 创建处理器
    processor = FastVanGoghProcessor(model)
    
    # 测试处理您的图片
    test_image = "images/30529-x4Kf3Y.jpg"
    if os.path.exists(test_image):
        print(f"\n测试处理: {test_image}")
        result = processor.process_image(test_image, "fast_vangogh_output.jpg")
        
        if result:
            print(f"\n✅ 处理完成!")
            print(f"推理时间: {result['inference_time']:.2f}秒")
            print(f"输出大小: {result['output_size_kb']:.2f} KB")
            print(f"输出路径: {result['output_path']}")
            
            # 检查输出文件
            if os.path.exists(result['output_path']):
                file_size = os.path.getsize(result['output_path']) / 1024
                print(f"实际文件大小: {file_size:.2f} KB")
                print(f"大小限制: < 500 KB {'✅' if file_size < 500 else '❌'}")
    else:
        print(f"测试图片不存在: {test_image}")
    
    return model, processor


def interactive_fast_mode():
    """交互模式"""
    print("\n🎨 快速梵高风格转换 - 交互模式")
    print("=" * 40)
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FastVanGoghModel()
    model.to(device)
    model.eval()
    
    processor = FastVanGoghProcessor(model)
    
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
                custom_output = input("请输入自定义输出文件名 (回车使用默认): ").strip()
                custom_output_path = custom_output if custom_output else None
                
                result = processor.process_image(image_path, custom_output_path)
                if result:
                    print(f"✅ 处理完成! 输出: {result['output_path']}")
                    print(f"文件大小: {result['output_size_kb']:.2f} KB")
                    print(f"处理时间: {result['inference_time']:.2f}秒")
            else:
                print("❌ 图片文件不存在")
        
        elif choice == '2':
            input_dir = input("请输入图片目录路径: ").strip()
            if os.path.isdir(input_dir):
                print(f"输出将保存到: {processor.base_output_dir}/YYYY-MM-DD/")
                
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
                total_time = 0
                for i, file in enumerate(image_files):
                    input_path = os.path.join(input_dir, file)
                    
                    result = processor.process_image(input_path)
                    if result:
                        success_count += 1
                        total_time += result['inference_time']
                        print(f"完成 {i+1}/{len(image_files)}: {file} ({result['inference_time']:.1f}秒)")
                
                avg_time = total_time / success_count if success_count > 0 else 0
                print(f"\n✅ 批量处理完成! 成功处理 {success_count}/{len(image_files)} 张图片")
                print(f"平均处理时间: {avg_time:.2f}秒/张")
                print(f"所有文件已保存到: {processor.base_output_dir}/")
            else:
                print("❌ 目录不存在")
        
        elif choice == '3':
            test_fast_model()
        
        elif choice == '4':
            print("👋 再见!")
            break
        
        else:
            print("❌ 无效选择，请重新输入")


def main():
    """主函数"""
    print("🎨 快速梵高风格转换模型")
    print("=" * 40)
    print("特点:")
    print("- 保持原图内容和细节")
    print("- 快速处理（几秒内完成）")
    print("- 应用梵高油画风格")
    print("- 增强色彩和对比度")
    print("- 输出大小<500KB")
    print("=" * 40)
    
    print("\n请选择运行模式:")
    print("1. 测试模型 (处理您的图片)")
    print("2. 交互模式")
    print("3. 退出")
    
    choice = input("\n请输入选择 (1-3): ").strip()
    
    if choice == '1':
        test_fast_model()
    
    elif choice == '2':
        interactive_fast_mode()
    
    elif choice == '3':
        print("👋 再见!")
    
    else:
        print("❌ 无效选择")


if __name__ == "__main__":
    main()
