#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TIF文件下采样工具 - 最终版本
TIF Downsampling Tool - Final Version

This script downsamples large TIFF files and saves them as optimized TIFF+JPEG format.
Optimized for the best balance between file size and quality.

Configuration:
- Downsample factor: 4x (configurable)
- Compression: TIFF + JPEG
- Quality: 75 (high quality, good compression)
- Output format: Tiled TIFF

Author: xiaohong xin
Date: 2025-10-26
Version: V1 (Final)
Project: Multi-Etiology Tubulointerstitial Nephritis Analysis
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path
import cv2
import tifffile
from datetime import datetime
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TIFFDownsampler:
    """
    TIFF文件下采样器
    TIFF File Downsampler
    
    Optimized for pathology image processing with high-quality JPEG compression
    in TIFF format for maximum compatibility and good file size.
    """
    
    def __init__(self, downsample_factor=4, quality=75, tile_size=512):
        """
        初始化下采样器
        Initialize downsampler
        
        Args:
            downsample_factor: 下采样倍数 (2, 4, 8, etc.)
            quality: JPEG质量 (1-100, recommended 70-80)
            tile_size: 瓦片大小 (256, 512, 1024)
        """
        self.downsample_factor = downsample_factor
        self.quality = quality
        self.tile_size = tile_size
        
        logger.info("="*70)
        logger.info("TIFF Downsampling Tool - Final Version")
        logger.info("="*70)
        logger.info(f"Configuration:")
        logger.info(f"  Downsample factor: {self.downsample_factor}x")
        logger.info(f"  Quality: {self.quality}")
        logger.info(f"  Tile size: {self.tile_size}×{self.tile_size}")
        logger.info(f"  Method: INTER_AREA (best for downsampling)")
        logger.info("="*70)
    
    def get_file_info(self, file_path):
        """
        获取文件信息
        Get file information
        """
        try:
            file_size = os.path.getsize(file_path) / (1024 * 1024)
            
            with tifffile.TiffFile(file_path) as tif:
                page = tif.pages[0]
                width = page.imagewidth
                height = page.imagelength
                dtype = page.dtype
                
                if len(page.shape) == 3:
                    channels = page.shape[2]
                else:
                    channels = 1
                    
            return {
                'file_size_mb': file_size,
                'width': width,
                'height': height,
                'channels': channels,
                'dtype': dtype,
                'shape': (height, width, channels) if channels > 1 else (height, width)
            }
        except Exception as e:
            logger.error(f"Error reading file info: {e}")
            return None
    
    def downsample_and_save(self, input_path, output_path):
        """
        下采样并保存
        Downsample and save
        
        Args:
            input_path: 输入文件路径
            output_path: 输出文件路径
            
        Returns:
            bool: 成功返回True，失败返回False
        """
        try:
            # 获取输入文件信息
            logger.info(f"\n{'='*70}")
            logger.info(f"Processing: {Path(input_path).name}")
            logger.info(f"{'='*70}")
            
            info = self.get_file_info(input_path)
            if info is None:
                return False
            
            logger.info(f"\nInput File Information:")
            logger.info(f"  File: {Path(input_path).name}")
            logger.info(f"  Size: {info['file_size_mb']:.2f} MB")
            logger.info(f"  Resolution: {info['width']:,} × {info['height']:,}")
            logger.info(f"  Channels: {info['channels']}")
            logger.info(f"  Data Type: {info['dtype']}")
            
            # 计算输出尺寸
            new_width = info['width'] // self.downsample_factor
            new_height = info['height'] // self.downsample_factor
            
            logger.info(f"\nDownsampling Parameters:")
            logger.info(f"  Factor: {self.downsample_factor}x")
            logger.info(f"  New Resolution: {new_width:,} × {new_height:,}")
            logger.info(f"  Pixel Reduction: {self.downsample_factor**2}x")
            
            # 读取图像
            logger.info(f"\n[1/3] Reading image...")
            start_time = datetime.now()
            
            with tifffile.TiffFile(input_path) as tif:
                img = tif.pages[0].asarray()
            
            read_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"  ✓ Image loaded: {img.shape}")
            logger.info(f"  ✓ Time: {read_time:.2f} seconds")
            
            # 下采样
            logger.info(f"\n[2/3] Downsampling image...")
            ds_start = datetime.now()
            
            img_resized = cv2.resize(
                img, 
                (new_width, new_height), 
                interpolation=cv2.INTER_AREA
            )
            
            ds_time = (datetime.now() - ds_start).total_seconds()
            logger.info(f"  ✓ Downsampled: {img_resized.shape}")
            logger.info(f"  ✓ Time: {ds_time:.2f} seconds")
            
            # 保存
            logger.info(f"\n[3/3] Saving output file...")
            logger.info(f"  Format: TIFF + JPEG compression")
            logger.info(f"  Quality: {self.quality}")
            logger.info(f"  Tile size: {self.tile_size}×{self.tile_size}")
            
            save_start = datetime.now()
            
            with tifffile.TiffWriter(output_path, bigtiff=True) as tif:
                tif.write(
                    img_resized,
                    compression='jpeg',
                    compressionargs={'level': self.quality},
                    photometric='rgb' if info['channels'] == 3 else 'minisblack',
                    tile=(self.tile_size, self.tile_size),
                    metadata={
                        'axes': 'YXC' if info['channels'] > 1 else 'YX',
                        'software': 'TIF Downsampling Tool V1',
                        'datetime': datetime.now().strftime('%Y:%m:%d %H:%M:%S'),
                        'description': f'Downsampled {self.downsample_factor}x from original'
                    }
                )
            
            save_time = (datetime.now() - save_start).total_seconds()
            logger.info(f"  ✓ File saved")
            logger.info(f"  ✓ Time: {save_time:.2f} seconds")
            
            # 输出统计
            output_size = os.path.getsize(output_path) / (1024 * 1024)
            total_time = (datetime.now() - start_time).total_seconds()
            compression_ratio = info['file_size_mb'] / output_size
            size_reduction = (1 - output_size / info['file_size_mb']) * 100
            
            logger.info(f"\n{'='*70}")
            logger.info(f"SUCCESS! Downsampling Complete")
            logger.info(f"{'='*70}")
            logger.info(f"\nOutput File Information:")
            logger.info(f"  File: {Path(output_path).name}")
            logger.info(f"  Path: {output_path}")
            logger.info(f"  Size: {output_size:.2f} MB")
            logger.info(f"  Resolution: {new_width:,} × {new_height:,}")
            
            logger.info(f"\nPerformance Metrics:")
            logger.info(f"  Compression Ratio: {compression_ratio:.1f}:1")
            logger.info(f"  Size Reduction: {size_reduction:.1f}%")
            logger.info(f"  Space Saved: {info['file_size_mb'] - output_size:.2f} MB")
            logger.info(f"  Total Time: {total_time:.2f} seconds")
            
            logger.info(f"\n{'='*70}")
            logger.info(f"✓ File is ready to use!")
            logger.info(f"{'='*70}\n")
            
            return True
            
        except Exception as e:
            logger.error(f"\n{'='*70}")
            logger.error(f"ERROR: Processing failed")
            logger.error(f"{'='*70}")
            logger.error(f"Error message: {str(e)}")
            logger.error(f"Please check the input file and try again.")
            logger.error(f"{'='*70}\n")
            return False


def main():
    """
    主函数
    Main function
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='TIF Downsampling Tool - Optimize large pathology images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 使用默认设置（4x下采样，Q75）
  python %(prog)s -i input.tif -o output.tif
  
  # 自定义下采样倍数和质量
  python %(prog)s -i input.tif -o output.tif -f 2 -q 85
  
  # 处理多个文件（批量模式）
  python %(prog)s -i input.tif -o output_dir/ --batch
  
Quality Guidelines:
  60-70: Smaller files, good for preview
  75-80: Best balance (recommended)
  85-95: Higher quality, larger files
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Input TIFF file path'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Output file path or directory'
    )
    
    parser.add_argument(
        '-f', '--factor',
        type=int,
        default=4,
        choices=[2, 4, 8, 16],
        help='Downsample factor (default: 4)'
    )
    
    parser.add_argument(
        '-q', '--quality',
        type=int,
        default=75,
        choices=range(50, 100),
        metavar='[50-99]',
        help='JPEG quality (default: 75)'
    )
    
    parser.add_argument(
        '-t', '--tile',
        type=int,
        default=512,
        choices=[256, 512, 1024],
        help='Tile size (default: 512)'
    )
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # 生成输出路径
    if os.path.isdir(args.output):
        # 如果输出是目录，自动生成文件名
        input_basename = Path(args.input).stem
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f"{input_basename}_downsampled{args.factor}x_q{args.quality}_{timestamp}.tif"
        output_path = os.path.join(args.output, output_filename)
    else:
        output_path = args.output
    
    # 创建输出目录
    os.makedirs(Path(output_path).parent, exist_ok=True)
    
    # 创建下采样器并处理
    downsampler = TIFFDownsampler(
        downsample_factor=args.factor,
        quality=args.quality,
        tile_size=args.tile
    )
    
    success = downsampler.downsample_and_save(args.input, output_path)
    
    if success:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    # 如果没有命令行参数，使用默认配置
    if len(sys.argv) == 1:
        logger.info("\n" + "="*70)
        logger.info("Running with default configuration")
        logger.info("="*70)
        
        # 默认配置
        INPUT_FILE = '/media/disk_sdb1/PAS_q4/q4_PAS_Tiff/K2012-0033-PAS.tif'
        OUTPUT_DIR = '/media/disk_sdb1/20251013/02.multimodal_pathology_diagnosis_20251015_235506_V1/04.panoptic_pretrained_inference_20251026_194500_V1/result'
        
        # 检查输入文件
        if not os.path.exists(INPUT_FILE):
            logger.error(f"\nDefault input file not found: {INPUT_FILE}")
            logger.error("Please specify input file using: -i /path/to/input.tif")
            logger.error("\nFor help, run: python {} -h".format(sys.argv[0]))
            sys.exit(1)
        
        # 生成输出文件名
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        input_basename = Path(INPUT_FILE).stem
        output_filename = f"{input_basename}_4x_tif_q75_{timestamp}.tif"
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        
        logger.info(f"\nDefault configuration:")
        logger.info(f"  Input: {INPUT_FILE}")
        logger.info(f"  Output: {output_path}")
        logger.info(f"  Factor: 4x")
        logger.info(f"  Quality: 75")
        logger.info("="*70 + "\n")
        
        # 创建下采样器并处理
        downsampler = TIFFDownsampler(
            downsample_factor=4,
            quality=75,
            tile_size=512
        )
        
        success = downsampler.downsample_and_save(INPUT_FILE, output_path)
        
        if success:
            sys.exit(0)
        else:
            sys.exit(1)
    else:
        # 使用命令行参数
        main()

