import torch
import os
import argparse
from types import SimpleNamespace
import yaml
import soundfile as sf
import warnings
from networks import network_wrapper
from utils.misc import reload_for_eval
from utils.decode import decode_one_audio

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def process_single_audio(input_path, output_path, config_path='config/inference/NPBRNet.yaml'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=config_path)
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--use-cuda', type=int)
    parser.add_argument('--sampling-rate', type=int)
    options = parser.parse_args()
    with open(options.config, encoding='utf-8') as config:
        settings = yaml.safe_load(config)
    settings.update({key: value for key, value in vars(options).items() if value is not None})
    args = SimpleNamespace(**settings)
    args.use_cuda = bool(args.use_cuda and torch.cuda.is_available())

    # 设置设备
    device = torch.device('cuda' if args.use_cuda and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 创建模型
    print('Creating model...')
    model = network_wrapper(args).se_network
    model.to(device)

    # 加载模型
    print('Loading model...')
    try:
        reload_for_eval(model, args.checkpoint_dir, args.use_cuda)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()
    with torch.no_grad():
        # 读取输入音频
        print(f"Processing audio: {input_path}")
        try:
            # 读取音频文件
            input_audio, sr = sf.read(input_path)
            if sr != args.sampling_rate:
                raise ValueError(f"Input audio sampling rate {sr} does not match required {args.sampling_rate}")

            output_audio = decode_one_audio(model, device, input_audio[None, :], args)

            # 保存输出音频
            output_dir = os.path.dirname(output_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)

            sf.write(output_path, output_audio, args.sampling_rate)
            print(f"Saved enhanced audio to: {output_path}")

        except Exception as e:
            print(f"Error processing audio: {e}")
            return

    print('Done!')


if __name__ == "__main__":
    # 示例：处理单个音频文件
    input_audio_path = 'data/input.wav'  # 替换为你的输入音频路径
    output_audio_path = 'outputs/NPBRNet/enhanced_output.wav'  # 替换为你的输出音频路径
    process_single_audio(input_audio_path, output_audio_path)