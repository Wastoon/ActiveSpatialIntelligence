# tests/test_agent_brain.py
import torch
import pytest
from models.agent_brain import GenerativeSpatialBrain

class MockLLMConfig:
    def __init__(self, hidden_size=768, vocab_size=50000):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

class MockLLMOutput:
    def __init__(self, logits, hidden_states=None):
        self.logits = logits
        self.hidden_states = hidden_states

class MockBaseLLM(torch.nn.Module):
    """模拟一个底座 Transformer 结构"""
    def __init__(self):
        super().__init__()
        self.config = MockLLMConfig()
        # 假设大模型总词表大小为 50000
        self.embedding = torch.nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.lm_head = torch.nn.Linear(768, 50000)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, output_hidden_states=False):
        # inputs_embeds: [B, Seq_Len, Hidden_Dim]
        B, S, H = inputs_embeds.shape
        hidden_states = torch.randn(B, S, 768, device=inputs_embeds.device)
        logits = self.lm_head(hidden_states)
        all_hidden = (hidden_states,) if output_hidden_states else None
        return MockLLMOutput(logits, all_hidden)

def test_agent_brain_uncertainty_and_active_perception_loop():
    # 1. 实例化模拟大模型底座与我们的通用推理空间大脑
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_transformer = MockBaseLLM().to(device)
    brain_agent = GenerativeSpatialBrain(base_llm_model=base_transformer, coord_vocab_size=100, codebook_size=1024).to(device)
    
    # 2. 模拟构建 Module 3 吐出的结构化空间记忆 XML 符号串与人类问答指令
    mock_memory_buffer = (
        "<obj id='obj_0'> <sid> sid_12 sid_45 sid_88 </sid> <pos> x_42 y_12 z_85 </pos> </obj>\n"
        "<obj id='obj_1'> <sid> sid_19 sid_73 sid_99 </sid> <pos> x_10 y_55 z_20 </pos> </obj>"
    )
    mock_user_prompt = "请帮我精准抓取那个长尾巴的金属开瓶器。"
    
    # 3. 验证训练期（Stage 2 PPO）的 Policy 前向损失解算
    mock_expert_action = torch.tensor([4], device=device) # 模拟专家动作：[EXECUTE_GRASP]
    outputs = brain_agent(mock_memory_buffer, mock_user_prompt, target_actions=mock_expert_action)
    
    assert "action_logits" in outputs
    assert "policy_loss" in outputs
    assert outputs["policy_loss"].shape == torch.Size([]) # Loss 应当是一个标量
    
    # 4. 验证测试/部署期的 [主动感知闭环条件控制状态机] 运转情况
    # 测试低阈值触发：故意调低阈值，逼其由于“不确定性”高而触发 [LOOK_CLOSELY] 主动感知
    decision_low_thresh = brain_agent.generate_active_perception_loop(
        mock_memory_buffer, mock_user_prompt, uncertainty_threshold=0.1
    )
    assert decision_low_thresh["action"] == "[LOOK_CLOSELY]"
    assert "空间信念熵值过高" in decision_low_thresh["thought"]
    
    # 测试高阈值触发：调高不确定性容忍度，模拟满足执行动作阈值
    # 由于 logits 是随机生成的，entropy 会很大，为了让其走 < threshold 的分支，
    # 我们把 threshold 设为一个极大的值。
    decision_high_thresh = brain_agent.generate_active_perception_loop(
        mock_memory_buffer, mock_user_prompt, uncertainty_threshold=1000.0
    )
    assert decision_high_thresh["action"] == "[EXECUTE_GRASP]"
    assert "动作分布熵低于阈值" in decision_high_thresh["thought"]
    
    print("GSBS-Agent action-state-machine contract test passed.")


def test_agent_brain_uses_configured_spatial_token_ranges():
    brain_agent = GenerativeSpatialBrain(
        base_llm_model=MockBaseLLM(),
        coord_vocab_size=10,
        codebook_size=16,
    )

    input_ids = brain_agent._context_to_input_ids("sid_17 x_2 y_2 z_2 sx_2 sy_2 sz_2", torch.device("cpu"))
    ids = input_ids.squeeze(0).tolist()

    assert ids[0] == brain_agent.sid_token_start + 1
    assert ids[1] == brain_agent.coord_token_start + 2
    assert ids[2] == brain_agent.coord_token_start + 10 + 2
    assert ids[3] == brain_agent.coord_token_start + 20 + 2
    assert ids[4] == brain_agent.coord_token_start + 30 + 2
    assert ids[5] == brain_agent.coord_token_start + 40 + 2
    assert ids[6] == brain_agent.coord_token_start + 50 + 2

    text_embeddings = torch.zeros(1, len(ids), brain_agent.hidden_dim)
    mixed_embeddings = brain_agent._inject_special_spatial_embeddings(input_ids, text_embeddings)
    assert not torch.equal(mixed_embeddings[:, 0], text_embeddings[:, 0])
    assert not torch.equal(mixed_embeddings[:, 1], text_embeddings[:, 1])


def test_agent_brain_action_logits_do_not_alias_lm_vocab_prefix():
    brain_agent = GenerativeSpatialBrain(base_llm_model=MockBaseLLM(), coord_vocab_size=10, codebook_size=16)
    outputs = brain_agent("<obj> <sid> sid_1 </sid> <pos> x_2 y_3 z_4 </pos> </obj>", "look")

    assert outputs["action_logits"].shape[-1] == len(brain_agent.action_tokens)
    assert outputs["full_logits"].shape[-1] == 50000
