# tests/test_memory_buffer.py
import torch
import pytest
from models.memory_buffer import SpatiotemporalMemoryBuffer

def test_memory_buffer_geometry_projection_and_tokenization():
    # 1. 初始化长期时空记忆缓冲区类
    buffer_manager = SpatiotemporalMemoryBuffer(coord_vocab_size=100, spatial_bounds=(-5.0, 5.0))
    
    # 2. 模拟构建前端 Module 1 & Module 2 瞬时输出的 Tensor 矩阵数据
    B, num_slots, H, W = 1, 4, 32, 32
    
    # 模拟 4 个物体的离散 SID Tokens (长度为 6)
    dummy_sid_tokens = torch.randint(0, 1024, (B, num_slots, 6))
    
    # 模拟 4 个 Slot 输出的 2D 实例掩码图
    dummy_recon_masks = torch.rand(B, num_slots, 1, H, W)
    # 故意让人工制造的 Slot 0 具备极高的中心像素聚集概率（模拟成功吸附杯子）
    dummy_recon_masks[0, 0, 0, 12:20, 12:20] = 0.9 
    
    # 模拟 𝝅³ 模型预测的尺度一致绝对深度图 (设物体距离相机 2.5 米)
    dummy_depth_map = torch.ones(B, H, W) * 2.5
    
    # 3. 模拟构建机器人/相机的内外参矩阵数据
    dummy_intrinsics = torch.tensor([[[32.0, 0.0, 16.0],
                                      [0.0, 32.0, 16.0],
                                      [0.0, 0.0, 1.0]]]) # [1, 3, 3]
    
    dummy_pose = torch.eye(4).unsqueeze(0) # [1, 4, 4] 相机位于世界原点
    
    # 4. 触发 System 2 几何解算、跨帧匹配与平滑更新主入口
    memory_string_output = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=dummy_sid_tokens,
        recon_masks=dummy_recon_masks,
        depth_map=dummy_depth_map,
        cam_intrinsics=dummy_intrinsics,
        cam_pose=dummy_pose
    )
    
    # 5. 断言验证输出结果的符号合规性
    assert isinstance(memory_string_output, str)
    assert "<obj id='obj_0'" in memory_string_output
    assert "<sid>" in memory_string_output
    assert "<pos>" in memory_string_output
    assert "x_" in memory_string_output
    
    # 验证长期记忆缓冲区是否成功将物体实例持久化注册入库
    assert "obj_0" in buffer_manager.persistent_memory
    assert buffer_manager.persistent_memory["obj_0"]["history_count"] == 1
    assert "status='active'" in memory_string_output
    assert "lifecycle='candidate'" in memory_string_output
    
    print("System 2 geometry projection and memory update contract test passed.")


def test_memory_buffer_lifecycle_and_spatial_matching():
    buffer_manager = SpatiotemporalMemoryBuffer(
        coord_vocab_size=100,
        spatial_bounds=(-5.0, 5.0),
        max_match_distance=1.0,
        max_missed_frames=1,
    )
    B, num_slots, H, W = 1, 1, 32, 32
    sid_tokens = torch.tensor([[[1, 2, 3, 4, 5, 6]]])
    masks = torch.zeros(B, num_slots, 1, H, W)
    masks[0, 0, 0, 12:20, 12:20] = 1.0
    depth = torch.ones(B, H, W) * 2.5
    intrinsics = torch.tensor([[[32.0, 0.0, 16.0],
                                [0.0, 32.0, 16.0],
                                [0.0, 0.0, 1.0]]])
    pose = torch.eye(4).unsqueeze(0)

    first = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=sid_tokens,
        recon_masks=masks,
        depth_map=depth,
        cam_intrinsics=intrinsics,
        cam_pose=pose,
    )
    assert "obj_0" in first
    assert buffer_manager.persistent_memory["obj_0"]["history_count"] == 1

    moved_pose = pose.clone()
    moved_pose[0, 0, 3] = 0.25
    second = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=sid_tokens,
        recon_masks=masks,
        depth_map=depth,
        cam_intrinsics=intrinsics,
        cam_pose=moved_pose,
    )
    assert "obj_0" in second
    assert "obj_1" not in second
    assert buffer_manager.persistent_memory["obj_0"]["history_count"] == 2

    empty_masks = torch.zeros_like(masks)
    occluded = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=sid_tokens,
        recon_masks=empty_masks,
        depth_map=depth,
        cam_intrinsics=intrinsics,
        cam_pose=moved_pose,
    )
    assert "status='occluded'" in occluded

    removed = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=sid_tokens,
        recon_masks=empty_masks,
        depth_map=depth,
        cam_intrinsics=intrinsics,
        cam_pose=moved_pose,
    )
    assert removed == ""
    assert "obj_0" not in buffer_manager.persistent_memory


def test_memory_buffer_accepts_normalized_low_value_masks():
    buffer_manager = SpatiotemporalMemoryBuffer(coord_vocab_size=100, spatial_bounds=(-5.0, 5.0))
    B, num_slots, H, W = 1, 12, 32, 32
    sid_tokens = torch.arange(num_slots * 6).view(1, num_slots, 6) % 1024
    masks = torch.full((B, num_slots, 1, H, W), 1.0 / num_slots)
    masks[0, 0, 0, 12:20, 12:20] = 0.2
    masks = masks / masks.sum(dim=1, keepdim=True)
    depth = torch.ones(B, 3, H, W) * 2.5
    intrinsics = torch.tensor([[[32.0, 0.0, 16.0],
                                [0.0, 32.0, 16.0],
                                [0.0, 0.0, 1.0]]])
    pose = torch.eye(4).unsqueeze(0)

    memory_string_output = buffer_manager.update_buffer_and_extract_tokens(
        sid_tokens=sid_tokens,
        recon_masks=masks,
        depth_map=depth,
        cam_intrinsics=intrinsics,
        cam_pose=pose,
    )
    assert "<obj id='obj_0'" in memory_string_output


def test_memory_buffer_ids_do_not_depend_on_slot_order():
    """A slot permutation must preserve persistent object identities."""
    buffer_manager = SpatiotemporalMemoryBuffer(
        coord_vocab_size=100, spatial_bounds=(-5.0, 5.0),
        max_match_distance=1.0, sid_match_threshold=6,
    )
    depth = torch.ones(1, 32, 32) * 2.5
    intrinsics = torch.tensor([[[32.0, 0.0, 16.0],
                                [0.0, 32.0, 16.0],
                                [0.0, 0.0, 1.0]]])
    pose = torch.eye(4).unsqueeze(0)
    masks = torch.zeros(1, 2, 1, 32, 32)
    masks[0, 0, 0, 8:14, 8:14] = 1.0
    masks[0, 1, 0, 18:24, 18:24] = 1.0
    sid = torch.tensor([[[1, 2, 3, 4], [5, 6, 7, 8]]])
    buffer_manager.update_buffer_and_extract_tokens(sid, masks, depth, intrinsics, pose)
    first_positions = {k: v['pos_3d'].clone() for k, v in buffer_manager.persistent_memory.items()}
    assert set(first_positions) == {'obj_0', 'obj_1'}

    permuted_masks = masks[:, [1, 0]]
    permuted_sid = sid[:, [1, 0]]
    buffer_manager.update_buffer_and_extract_tokens(
        permuted_sid, permuted_masks, depth, intrinsics, pose
    )
    assert all(v['history_count'] == 2 for v in buffer_manager.persistent_memory.values())
    for key, old_position in first_positions.items():
        assert torch.allclose(buffer_manager.persistent_memory[key]['pos_3d'], old_position)
        assert buffer_manager.persistent_memory[key]['lifecycle'] == 'confirmed'


def test_memory_buffer_records_sid_and_world_geometry_stability():
    buffer_manager = SpatiotemporalMemoryBuffer(
        coord_vocab_size=100, spatial_bounds=(-5.0, 5.0),
        max_match_distance=1.0, sid_match_threshold=6,
    )
    masks = torch.zeros(1, 1, 1, 32, 32)
    masks[0, 0, 0, 12:20, 12:20] = 1.0
    sid = torch.tensor([[[1, 2, 3, 4]]])
    depth = torch.ones(1, 32, 32) * 2.5
    intrinsics = torch.tensor([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]])
    pose = torch.eye(4).unsqueeze(0)
    buffer_manager.update_buffer_and_extract_tokens(sid, masks, depth, intrinsics, pose)
    buffer_manager.update_buffer_and_extract_tokens(sid, masks, depth, intrinsics, pose)
    obj = buffer_manager.persistent_memory['obj_0']
    assert obj['sid_stability'] == pytest.approx(1.0)
    assert obj['world_geometry_stability'] == pytest.approx(1.0)
    assert obj['last_observation_residual']['sid_edit_distance'] == pytest.approx(0.0)
