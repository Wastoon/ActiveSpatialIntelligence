# tests/test_data_pipeline.py
import os
import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from data_pipeline.dataset import EmbodiedSpatialDataset

@pytest.fixture
def dummy_h5_dataset():
    """创建一个虚拟的 HDF5 空间特征集用于自动化测试"""
    test_h5_path = "tests/dummy_spatial_data.h5"
    
    with h5py.File(test_h5_path, 'w') as f:
        for i in range(4): # 生成 4 个虚拟的 Episode 数据
            ep = f.create_group(f"episode_{i}")
            frames = ep.create_group("frames")
            frames.create_dataset('rgb', data=np.random.rand(2, 3, 64, 64).astype(np.float32))
            frames.create_dataset('depth', data=np.random.randn(2, 1, 64, 64).astype(np.float32))
            frames.create_dataset('normal', data=np.random.randn(2, 3, 64, 64).astype(np.float32))
            ep.create_dataset('siglip_features', data=np.random.randn(2, 768, 16, 16).astype(np.float32))
            ep.create_dataset('ego_motion', data=np.stack([np.eye(4).astype(np.float32) for _ in range(2)]))
            ep.create_dataset(
                'cam_intrinsics',
                data=np.stack([np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]], dtype=np.float32) for _ in range(2)])
            )
            
    yield test_h5_path
    
    # 测试结束后，自动清理产生的磁盘垃圾文件
    if os.path.exists(test_h5_path):
        os.remove(test_h5_path)

def test_dataset_loading_and_dataloader_multiprocess(dummy_h5_dataset):
    """验证数据加载 Schema 的完整性与 DataLoader 多进程 Worker 的抗噪安全性"""
    # 1. 实例化我们的多模态空间数据管道
    dataset = EmbodiedSpatialDataset(h5_path=dummy_h5_dataset, is_training=True)
    assert len(dataset) == 4
    
    # 2. 模拟真实训练：将 num_workers 设为 2，强行测试多进程延迟加载是否死锁
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2)
    
    for batch in dataloader:
        # 验证基础重构特征的张量形状与精度的正确性
        assert batch["frames"]["rgb"].shape == (2, 3, 64, 64)
        assert batch["frames"]["depth"].shape == (2, 3, 64, 64)
        assert batch["frames"]["normal"].shape == (2, 3, 64, 64)
        assert batch["siglip_features"].shape == (2, 768, 64, 64)
        assert batch["ego_motion"].shape == (2, 4, 4)
        assert batch["cam_intrinsics"].shape == (2, 3, 3)
        
        # 验证数据类型是否已被安全转换为 PyTorch 浮点型张量
        assert batch["frames"]["rgb"].dtype == torch.float32
        assert isinstance(batch["episode_id"], list)
        
    dataset.close()
    print("✅ data_pipeline 单元测试全部通过！多进程 HDF5 安全闭环验证无误。")


def test_dataset_sequence_window_and_intrinsics_scaling(dummy_h5_dataset):
    dataset = EmbodiedSpatialDataset(
        h5_path=dummy_h5_dataset,
        is_training=True,
        target_size=(32, 32),
        sequence_length=2,
        frame_stride=1,
    )
    assert len(dataset) == 4

    sample = dataset[0]
    assert sample["frames"]["rgb"].shape == (2, 3, 32, 32)
    assert sample["frames"]["depth"].shape == (2, 3, 32, 32)
    assert sample["frames"]["normal"].shape == (2, 3, 32, 32)
    assert sample["siglip_features"].shape == (2, 768, 32, 32)
    assert sample["cam_pose"].shape == (2, 4, 4)
    assert sample["cam_intrinsics"].shape == (2, 3, 3)
    assert sample["frame_indices"].tolist() == [0, 1]
    assert sample["has_real_intrinsics"] is True

    # Original fixture intrinsics are for 64x64; resizing to 32x32 must scale focal
    # lengths and principal point by 0.5 for metric projection consistency.
    assert torch.allclose(sample["cam_intrinsics"][0, 0, 0], torch.tensor(25.0))
    assert torch.allclose(sample["cam_intrinsics"][0, 1, 1], torch.tensor(25.0))
    assert torch.allclose(sample["cam_intrinsics"][0, 0, 2], torch.tensor(16.0))
    assert torch.allclose(sample["cam_intrinsics"][0, 1, 2], torch.tensor(16.0))


def test_dataset_can_index_all_temporal_windows(tmp_path):
    h5_path = tmp_path / "windows.h5"
    with h5py.File(h5_path, "w") as f:
        frames = f.create_group("frames")
        frames.create_dataset('rgb', data=np.random.rand(4, 3, 16, 16).astype(np.float32))
        frames.create_dataset('depth', data=np.random.randn(4, 1, 16, 16).astype(np.float32))
        frames.create_dataset('normal', data=np.random.randn(4, 3, 16, 16).astype(np.float32))
        f.create_dataset('siglip_features', data=np.random.randn(4, 768, 4, 4).astype(np.float32))
        f.create_dataset('ego_motion', data=np.stack([np.eye(4).astype(np.float32) for _ in range(4)]))

    dataset = EmbodiedSpatialDataset(
        h5_path=str(h5_path),
        sequence_length=2,
        frame_stride=1,
        index_all_frames=True,
    )
    assert len(dataset) == 3
    assert dataset[0]["frame_indices"].tolist() == [0, 1]
    assert dataset[1]["frame_indices"].tolist() == [1, 2]


def test_dataset_reads_optional_rl_fields(tmp_path):
    h5_path = tmp_path / "oxe_fields.h5"
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as f:
        f.attrs["episode_id"] = "oxe_fixture"
        f.attrs["source_dataset"] = "bridge"
        f.attrs["source_version"] = "0.1.0"
        f.attrs["source_split"] = "train"
        f.attrs["image_key"] = "steps/observation/image"
        f.attrs["language_key"] = "steps/observation/natural_language_instruction"
        f.attrs["action_schema"] = '{"type":"flat","dim":7}'
        frames = f.create_group("frames")
        frames.create_dataset('rgb', data=np.random.rand(3, 3, 16, 16).astype(np.float32))
        frames.create_dataset('depth', data=np.random.rand(3, 1, 16, 16).astype(np.float32))
        frames.create_dataset('normal', data=np.random.rand(3, 3, 16, 16).astype(np.float32))
        f.create_dataset('siglip_features', data=np.random.randn(3, 768, 4, 4).astype(np.float32))
        f.create_dataset('ego_motion', data=np.stack([np.eye(4).astype(np.float32) for _ in range(3)]))
        f.create_dataset('robot_action', data=np.arange(21, dtype=np.float32).reshape(3, 7))
        f.create_dataset('reward', data=np.array([0.0, 0.5, 1.0], dtype=np.float32))
        f.create_dataset('discount', data=np.array([1.0, 1.0, 0.0], dtype=np.float32))
        f.create_dataset('is_first', data=np.array([True, False, False], dtype=np.bool_))
        f.create_dataset('is_last', data=np.array([False, False, True], dtype=np.bool_))
        f.create_dataset('is_terminal', data=np.array([False, False, True], dtype=np.bool_))
        f.create_dataset(
            'language_instruction',
            data=np.asarray(["pick", "place", "done"], dtype=object),
            dtype=string_dtype,
        )

    dataset = EmbodiedSpatialDataset(
        h5_path=str(h5_path),
        sequence_length=2,
        frame_stride=1,
        index_all_frames=True,
        max_robot_action_dim=10,
    )
    sample = dataset[1]
    assert sample["frame_indices"].tolist() == [1, 2]
    assert sample["robot_action"].shape == (2, 10)
    assert sample["robot_action_dim"].item() == 7
    assert sample["robot_action_mask"][0, :7].all()
    assert not sample["robot_action_mask"][0, 7:].any()
    assert torch.allclose(sample["robot_action"][0, :7], torch.arange(7, 14, dtype=torch.float32))
    assert sample["reward"].tolist() == pytest.approx([0.5, 1.0])
    assert sample["discount"].tolist() == pytest.approx([1.0, 0.0])
    assert sample["is_terminal"].tolist() == [False, True]
    assert sample["language_instruction"] == ["place", "done"]
    assert sample["source_dataset"] == "bridge"
    assert sample["image_key"] == "steps/observation/image"


def test_dataset_defaults_missing_rl_fields(tmp_path):
    h5_path = tmp_path / "no_rl_fields.h5"
    with h5py.File(h5_path, "w") as f:
        frames = f.create_group("frames")
        frames.create_dataset('rgb', data=np.random.rand(2, 3, 16, 16).astype(np.float32))
        frames.create_dataset('depth', data=np.random.randn(2, 1, 16, 16).astype(np.float32))
        frames.create_dataset('normal', data=np.random.randn(2, 3, 16, 16).astype(np.float32))
        f.create_dataset('siglip_features', data=np.random.randn(2, 768, 4, 4).astype(np.float32))
        f.create_dataset('ego_motion', data=np.stack([np.eye(4).astype(np.float32) for _ in range(2)]))

    dataset = EmbodiedSpatialDataset(h5_path=str(h5_path), sequence_length=2)
    sample = dataset[0]
    assert sample["has_robot_action"] is False
    assert sample["robot_action"].shape == (2, 128)
    assert not sample["robot_action_mask"].any()
    assert sample["reward"].tolist() == pytest.approx([0.0, 0.0])
    assert sample["discount"].tolist() == pytest.approx([1.0, 1.0])
    assert sample["language_instruction"] == ["", ""]
