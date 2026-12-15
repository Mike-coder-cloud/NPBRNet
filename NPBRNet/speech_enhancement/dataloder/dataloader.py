import numpy as np
import math, os, csv
import torchaudio
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.distributed as dist

import soundfile as sf
#import cv2 as cv

from torch.utils.data import Dataset
import torch.utils.data as data
import os 
import sys
sys.path.append(os.path.dirname(__file__))

from misc import read_and_config_file
#import multiprocessing as mp
import librosa
import random
EPS = 1e-6
MAX_WAV_VALUE = 32768.0
# 使用 soundfile 读取音频文件，返回波形数据和采样率。
# 对音频进行归一化（audio_norm），通过 RMS（均方根）缩放音频到目标幅度。
# 如果采样率与目标不匹配，使用 librosa.resample 重采样。
# 如果音频是多通道，取第一个通道。
# 返回：归一化后的波形和缩放因子
def audioread(path, sampling_rate):
    data, fs = sf.read(path)    
    data, scalar = audio_norm(data)
    if fs != sampling_rate:
        data = librosa.resample(data, orig_sr=fs, target_sr=sampling_rate)
    if len(data.shape) >1:
        data = data[:, 0]    
    return  data, scalar
# 对输入波形进行两次归一化：
#
# 基于整体 RMS 缩放到目标幅度（-25 dB）。
# 基于高于平均功率的样本 RMS 再次缩放。
#
#
# 返回：归一化波形和缩放因子倒数。
def audio_norm(x):
    rms = (x ** 2).mean() ** 0.5
    scalar = 10 ** (-25 / 20) / (rms + EPS)
    x = x * scalar
    pow_x = x**2
    avg_pow_x = pow_x.mean()
    rmsx = pow_x[pow_x>avg_pow_x].mean()**0.5
    scalarx = 10 ** (-25 / 20) / (rmsx + EPS)
    x = x * scalarx
    return x, 1/(scalar * scalarx + EPS)
# DataReader 类
# 作用：从文件列表（由 read_and_config_file 读取）加载音频数据。
# 初始化：
# 接受 args 参数，包含 input_path（文件列表路径）和 sampling_rate。
# 方法：
# extract_feature(path)：
# 读取音频文件，调用 audioread 获取波形。
# 将波形重塑为 (1, T) 格式（T 为时间步长）。
# 返回波形、文件名、长度和缩放因子。
# __len__：返回文件列表长度。
# __getitem__：根据索引调用 extract_feature
class DataReader(object):
    def __init__(self, args):
        self.file_list = read_and_config_file(args.input_path, decode=True)
        self.sampling_rate = args.sampling_rate
    def extract_feature(self, path):
        #path = path['inputs']
        utt_id = path.split('/')[-1]
        data, scalar = audioread(path, self.sampling_rate) #.astype(np.float32)
        data = data.astype(np.float32)
        inputs = np.reshape(data, [1, data.shape[0]])
        return inputs, utt_id, data.shape[0], scalar

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        return self.extract_feature(self.file_list[index])
# Wave_Processor 类
#
# 作用：处理波形数据，确保输入和标签波形长度一致。
# 方法：
#
# process(path, segment_length, sampling_rate)：
#
# 读取输入和标签音频（inputs 和 labels）。
# 如果波形长度小于 segment_length，用零填充到指定长度。
# 如果波形长度大于等于 segment_length，随机裁剪一段固定长度。
# 返回裁剪或填充后的输入和标签波形。
class Wave_Processor(object):
    def process(self, path, segment_length, sampling_rate):         
        wave_inputs,_ = audioread(path['inputs'], sampling_rate)
        wave_labels,_ = audioread(path['labels'], sampling_rate)
        len_wav = wave_labels.shape[0]
        if wave_inputs.shape[0] < segment_length:
            padded_inputs = np.zeros(segment_length, dtype=np.float32)
            padded_labels = np.zeros(segment_length, dtype=np.float32)
            padded_inputs[:wave_inputs.shape[0]] = wave_inputs
            padded_labels[:wave_labels.shape[0]] = wave_labels
        else:
            st_idx = random.randint(0, len_wav - segment_length)
            padded_inputs = wave_inputs[st_idx:st_idx+segment_length]
            padded_labels = wave_labels[st_idx:st_idx+segment_length]
        return padded_inputs, padded_labels
# Fbank_Processor 类
#
# 作用：从波形提取梅尔滤波器组特征（Fbank）及其差分。
# 方法：
#
# process(inputs, args)：
#
# 根据 args 配置（窗口长度、步长、梅尔滤波器数量等）提取 Fbank 特征。
# 使用 torchaudio.compliance.kaldi.fbank 计算 Fbank。
# 计算一阶差分（delta）和二阶差分（delta-delta）。
# 将 Fbank、delta 和 delta-delta 沿特征维度拼接。
# 返回拼接后的特征（NumPy 数组）
class Fbank_Processor(object):
    def process(self, inputs, args):
        frame_length = int(args.win_len/args.sampling_rate * 1000)
        frame_shift = int(args.win_inc/args.sampling_rate * 1000)

        fbank_config={
        "dither":1.0,
        "frame_length": frame_length,
        "frame_shift": frame_shift,
        "num_mel_bins": args.num_mels, 
        "sample_frequency": args.sampling_rate, 
        "window_type": args.win_type
        }

        inputs = torch.FloatTensor(inputs * MAX_WAV_VALUE)
        fbank = torchaudio.compliance.kaldi.fbank(inputs.unsqueeze(0), **fbank_config)
        ##add delta and delta-delta
        fbank_tr = torch.transpose(fbank, 0, 1)
        fbank_delta = torchaudio.functional.compute_deltas(fbank_tr)
        fbank_delta_delta = torchaudio.functional.compute_deltas(fbank_delta)
        fbank_delta = torch.transpose(fbank_delta, 0, 1)
        fbank_delta_delta = torch.transpose(fbank_delta_delta, 0, 1)
        fbanks = torch.cat([fbank, fbank_delta, fbank_delta_delta], dim=1)               
        return fbanks.numpy()
# 5. AudioDataset 类
#
# 作用：PyTorch 数据集类，整合波形和特征处理。
# 初始化：
#
# 接受 args（参数配置）、data_type（train、val 或 test）。
# 根据 data_type 加载对应的文件列表（tr_list、cv_list 或 tt_list）。
# 初始化 Wave_Processor 和 Fbank_Processor。
# 计算 segment_length（采样率 × 最大长度）。
#
#
# 方法：
#
# __len__：返回文件列表长度。
# __getitem__：
#
# 加载并处理输入和标签波形（通过 Wave_Processor）。
# 如果 args.load_fbank 不为 None，提取 Fbank 特征。
# 返回波形（输入和标签）或波形+特征。
class AudioDataset(Dataset):

    def __init__(
            self,
            args,
            data_type,
            #processer=Processer(),
        ):
        '''
            scp_file_name: the list include:[input_wave_path, output_wave_path, duration]
            spk_emb_scp: a speaker embedding ark's scp 
            processer: a processer class to handle wave data 
        '''
        self.args = args
        self.sampling_rate = args.sampling_rate
        if data_type == 'train':
            self.wav_list = read_and_config_file(args.tr_list)
        elif data_type == 'val':
            self.wav_list = read_and_config_file(args.cv_list)
        elif data_type == 'test':
            self.wav_list = read_and_config_file(args.tt_list)
        else:
            print(f'Data type: {data_type} is unknown!')
        self.wav_processor = Wave_Processor()
        self.fbank_processor = Fbank_Processor()
        self.segment_length = self.sampling_rate*self.args.max_length #to clip data in a fix length segment
        print(f'No. {data_type} files: {len(self.wav_list)}')

    def __len__(self):
        return len(self.wav_list)

    def __getitem__(self, index):
        data_info = self.wav_list[index]
        inputs, labels = self.wav_processor.process({'inputs':data_info['inputs'],'labels':data_info['labels']}, self.segment_length, self.sampling_rate)
        if self.args.load_fbank is not None:
            fbanks = self.fbank_processor.process(inputs, self.args)
            return inputs * MAX_WAV_VALUE, labels * MAX_WAV_VALUE, fbanks
        return inputs, labels 
# zero_pad_concat 函数
#
# 作用：将一批波形或特征填充到相同长度。
# 逻辑：
#
# 找到输入中的最大时间步长 max_t。
# 创建零填充矩阵（支持 1D 或 2D 输入）。
# 将每个输入填充到 max_t，返回填充后的矩阵。
def zero_pad_concat(self, inputs):
    max_t = max(inp.shape[0] for inp in inputs)
    shape=None
    if len(inputs[0].shape) == 1:
        shape = (len(inputs), max_t)
    elif len(inputs[0].shape) == 2:
        shape = (len(inputs), max_t,inputs[0].shape[1])
    #print(shape)
    input_mat = np.zeros(shape, dtype=np.float32)
    for e, inp in enumerate(inputs):
        if len(inp.shape) == 1:
            input_mat[e,:inp.shape[0]] = inp # no padding
        elif len(inp.shape) == 2:
            input_mat[e,:inp.shape[0],:] = inp
    return input_mat
# collate_fn_2x_wavs 和 collate_fn_2x_wavs_fbank
#
# collate_fn_2x_wavs：
#
# 用于处理仅返回波形的批次。
# 将输入和标签转换为 PyTorch 张量。
def collate_fn_2x_wavs(data):
    inputs, labels = zip(*data)
    x = torch.FloatTensor(inputs)
    y = torch.FloatTensor(labels)
    return x, y

def collate_fn_2x_wavs_fbank(data):
    inputs, labels, fbanks = zip(*data)
    #seq_lens = torch.IntTensor([i.shape[0] for i in fbanks])
    x = torch.FloatTensor(inputs)
    y = torch.FloatTensor(labels)
    z = torch.FloatTensor(fbanks)
    return x, y, z #, seq_lens 

class DistributedSampler(data.Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # indices = torch.randperm(len(self.dataset), generator=g).tolist()
            ind = torch.randperm(int(len(self.dataset)/self.num_replicas), generator=g)*self.num_replicas
            indices = []
            for i in range(self.num_replicas):
                indices = indices + (ind+i).tolist()
        else:
            indices = list(range(len(self.dataset)))
        # add extra samples to make it evenly divisible
        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size
        # subsample
        # indices = indices[self.rank:self.total_size:self.num_replicas]
        indices = indices[self.rank*self.num_samples:(self.rank+1)*self.num_samples]
        assert len(indices) == self.num_samples
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

# get_dataloader 函数
#
# 作用：创建 PyTorch 数据加载器。
# 逻辑：
#
# 初始化 AudioDataset。
# 如果启用分布式训练（args.distributed），创建 DistributedSampler。
# 根据网络类型（NPBRNet、MossFormerGAN_SE_16K、FRCRNLite_SE_16K 或 MossFormer2_SE_48K）选择 collate_fn。
# 创建 DataLoader，设置批次大小、采样器、线程数等。
#
#
# 返回：采样器和数据加载器。
def get_dataloader(args, data_type):
    datasets = AudioDataset(
                args=args,
                data_type=data_type)

    sampler = DistributedSampler(
        datasets,
        num_replicas=args.world_size,
        rank=args.local_rank) if args.distributed else None

    if args.network == 'NPBRNet' or args.network == 'MossFormerGAN_SE_16K' or args.network == 'FRCRNLite_SE_16K'or args.network == 'LCRNET_SE_16K':
        collate_fn = collate_fn_2x_wavs
    elif args.network == 'MossFormer2_SE_48K':
        collate_fn = collate_fn_2x_wavs_fbank
    else:
        print(f'in dataloader, please specify a correct network type using args.network!')
        return
    generator = data.DataLoader(datasets,
            batch_size = args.batch_size,
            shuffle = (sampler is None),
            collate_fn=collate_fn,
            num_workers = args.num_workers,
            sampler=sampler)
    return sampler, generator
    
