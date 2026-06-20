"""agent_client.py

异步 MCP stdio 客户端示例：
 - 启动同目录的 mcp_server.py 作为子进程（stdio 通信）
 - 读取 prompts.txt 作为系统提示
 - 拉取工具列表并打印
 - 保留原有 MCP 工具调用流程
 - 将工具返回内容与用户输入一起送给大模型，生成精简分层复习备忘录

运行：
  python agent_client.py
"""

import asyncio
import json
import sys
import os
import re
import traceback
from typing import Any, Dict, List, Optional
import requests


async def read_prompts(path: str = "prompts.txt") -> str:
	try:
		with open(path, "r", encoding="utf-8") as f:
			return f.read()
	except Exception:
		return ""  # 如果读取失败，返回空字符串


class MCPClient:
	"""基于 JSON-RPC over stdio 与 mcp_server 子进程通信的简易客户端。"""

	def __init__(self, server_cmd: List[str]):
		self.server_cmd = server_cmd
		self.proc = None
		self._id = 0
		self._pending: Dict[int, asyncio.Future] = {}

	async def start(self):
		env = os.environ.copy()
		env.setdefault("PYTHONIOENCODING", "utf-8")
		env.setdefault("PYTHONUTF8", "1")
		self.proc = await asyncio.create_subprocess_exec(
			*self.server_cmd,
			stdin=asyncio.subprocess.PIPE,
			stdout=asyncio.subprocess.PIPE,
			stderr=asyncio.subprocess.PIPE,
			env=env,
		)
		# 启动一个任务读取 stdout
		asyncio.create_task(self._read_stdout_loop())
		asyncio.create_task(self._read_stderr_loop())

	async def _read_stdout_loop(self):
		assert self.proc and self.proc.stdout
		while True:
			line = await self.proc.stdout.readline()
			if not line:
				break
			try:
				text = line.decode("utf-8").strip()
			except Exception:
				text = line.decode("latin-1").strip()
			# 尝试解析为 JSON
			try:
				msg = json.loads(text)
			except Exception:
				print(f"[server stdout] {text}")
				continue

			# 如果是响应，按 id 分发
			if isinstance(msg, dict) and msg.get("id") is not None:
				rid = msg.get("id")
				fut = self._pending.pop(rid, None)
				if fut and not fut.done():
					fut.set_result(msg)
				else:
					print(f"[client] 未知响应 id={rid} 内容: {msg}")
			else:
				print(f"[server event] {msg}")

	async def _read_stderr_loop(self):
		assert self.proc and self.proc.stderr
		while True:
			chunk = await self.proc.stderr.readline()
			if not chunk:
				break
			try:
				print("[server err]", chunk.decode("utf-8").rstrip())
			except Exception:
				print("[server err]", chunk)

	async def send_request(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: int = 15) -> Dict[str, Any]:
		if not self.proc or self.proc.stdin.is_closing():
			raise RuntimeError("server process not running")
		self._id += 1
		req_id = self._id
		payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
		raw = json.dumps(payload, ensure_ascii=False) + "\n"
		# 写入 stdin
		try:
			self.proc.stdin.write(raw.encode("utf-8"))
			await self.proc.stdin.drain()
		except Exception as e:
			raise RuntimeError(f"写入 server stdin 失败: {e}")

		# 等待响应
		fut = asyncio.get_event_loop().create_future()
		self._pending[req_id] = fut
		try:
			res = await asyncio.wait_for(fut, timeout=timeout)
			return res
		except asyncio.TimeoutError:
			self._pending.pop(req_id, None)
			return {"error": f"请求超时 id={req_id}"}

	async def stop(self):
		try:
			await self.send_request("shutdown", {}, timeout=3)
		except Exception:
			pass
		if self.proc:
			try:
				self.proc.terminate()
			except Exception:
				pass


def extract_tool_text(payload: Any) -> str:
	"""从工具返回结果中提取纯文本内容。"""
	if isinstance(payload, dict):
		if isinstance(payload.get("result"), dict):
			result = payload["result"]
			if isinstance(result.get("text"), str):
				return result["text"]
			if isinstance(result.get("content"), str):
				return result["content"]
			return json.dumps(result, ensure_ascii=False, indent=2)
		if isinstance(payload.get("text"), str):
			return payload["text"]
		return json.dumps(payload, ensure_ascii=False, indent=2)
	if isinstance(payload, str):
		return payload
	return str(payload)


async def call_llm_api(messages: List[Dict[str, str]], timeout: int = 60) -> str:
	"""调用 DeepSeek 的 Chat Completions API。"""
	api_key = os.getenv("DEEPSEEK_API_KEY")
	if not api_key:
		raise RuntimeError("未配置 DEEPSEEK_API_KEY，请先设置环境变量后再运行")

	base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
	model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
	url = f"{base_url}/chat/completions"
	payload = {
		"model": model,
		"messages": messages,
		"temperature": 0.2,
		"stream": False,
	}

	def _post() -> requests.Response:
		return requests.post(
			url,
			headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
			json=payload,
			timeout=timeout,
		)

	response = await asyncio.to_thread(_post)
	response.raise_for_status()
	data = response.json()

	choices = data.get("choices") or []
	if not choices:
		raise RuntimeError(f"模型返回为空: {data}")

	message = choices[0].get("message", {})
	content = message.get("content")
	if isinstance(content, list):
		parts = []
		for item in content:
			if isinstance(item, dict):
				text = item.get("text") or item.get("content") or ""
				if isinstance(text, str):
					parts.append(text)
			else:
				parts.append(str(item))
		return "".join(parts)
	if isinstance(content, str):
		return content
	return json.dumps(content, ensure_ascii=False, indent=2)


# -----------------------------
# URL 提取 / 规范化
# -----------------------------

# 严格匹配 http/https 完整链接, 不匹配 www./裸域名, 避免把"网页"等词误判
_URL_PATTERN = re.compile(
	r'https?://[A-Za-z0-9][A-Za-z0-9\-._~:/?#@!$&\'()*+;=%]*',
	re.IGNORECASE,
)
# 提取后需要剥离的尾部常见标点 (中英文)
_TRAILING_PUNCT = ".,;:!?'\")}]，,。;;！!？)」』"


def extract_user_urls(text: str) -> List[str]:
	"""从用户输入中提取所有完整 http/https 链接 (去重保序, 清理尾部标点)。"""
	if not text:
		return []
	seen = set()
	result: List[str] = []
	for url in _URL_PATTERN.findall(text):
		# 清理尾部中英文标点 (如 "https://example.com,", "https://example.com。")
		while url and url[-1] in _TRAILING_PUNCT:
			url = url[:-1]
		if not url:
			continue
		key = url.lower()
		if key in seen:
			continue
		seen.add(key)
		result.append(url)
	return result


def choose_tools(user_input: str) -> List[Dict[str, Any]]:
	"""根据用户输入意图严格分层决定调用哪些工具。

	规则:
	  1. 提取到有效 http(s) URL:
	     - 仅返回 fetch_web_content 调用, 禁止同时调用 read_local_file
	     - 如果同时出现本地文档关键词, 才额外追加 read_local_file (URL 必须是用户输入的)
	  2. 无 URL, 但包含"文档/本地文件/笔记"等关键词: 仅调用 read_local_file
	  3. 既无 URL 又无本地关键词: 兜底调用 read_local_file
	  4. 禁止硬编码百度, URL 必须来自用户输入
	"""
	text = user_input.strip()
	lower = text.lower()
	urls = extract_user_urls(text)
	local_keywords = ["文档", "文件", "本地", "笔记", "资料"]
	wants_local = any(kw in lower for kw in local_keywords)
	selected: List[Dict[str, Any]] = []

	if urls:
		# 规则 1: 提取到有效 URL, 优先调用 fetch_web_content, 参数必须是用户输入的 URL
		for u in urls:
			selected.append({
				"tool": "fetch_web_content",
				"params": {"url": u},
			})
		# 仅当用户同时提到本地关键词, 才追加 read_local_file 作为补充
		if wants_local:
			selected.append({
				"tool": "read_local_file",
				"params": {"file_path": "./test_note.md"},
			})
		return selected

	# 规则 2/3: 无 URL
	if wants_local or not selected:
		selected.append({
			"tool": "read_local_file",
			"params": {"file_path": "./test_note.md"},
		})
	return selected


async def build_review_memo(system_prompt: str, user_input: str, tool_texts: List[tuple[str, str]]) -> str:
	"""把用户需求、工具返回的原始资料和输出要求严格分段后发送给模型。

	三段结构:
		1. 用户需求
		2. 本地文档原文与工具返回原始资料（raw_text 完整放入, 网页优先, 本地补充）
		3. 输出要求 (含资料来源标注规则)

	数据源优先级:
		- 有网页内容时, 以网页资料为核心, 本地仅作补充
		- 无网页或网页无效 (含"无有效复习资料"提示) 时, 标注"网页未获取有效学习资料"
		- 任何情况下都必须在备忘录开头标注资料来源
	"""
	if not tool_texts:
		raise RuntimeError("没有可供总结的工具返回内容")
	# 兜底: 过滤空内容, 保证至少有资料可用
	cleaned = [(label, (raw or "").strip()) for label, raw in tool_texts]
	cleaned = [item for item in cleaned if item[1]]
	if not cleaned:
		raise RuntimeError("工具返回内容均为空, 无法生成备忘录")

	# 区分数据源: 网页内容 vs 本地文档
	web_items = [item for item in cleaned if item[0] == "网页内容"]
	local_items = [item for item in cleaned if item[0] == "本地文档"]
	has_valid_web = False
	for _label, text in web_items:
		# 工具侧会把"无有效复习资料"作为固定提示返回, 命中即视为无效
		if "无有效复习资料" in text or "未能提取到正文" in text or "请求超时" in text or "404" in text[:20] or "HTTP 错误" in text:
			continue
		has_valid_web = True
		break

	# 网页放前面 (核心), 本地放后面 (补充)
	ordered = web_items + local_items
	material_blocks = []
	for idx, (label, text) in enumerate(ordered, start=1):
		material_blocks.append(
			f"--- 资料 {idx} ({label}) ---\n{text}\n--- 资料 {idx} END ---"
		)
	combined_material = "\n\n".join(material_blocks)

	# 资料来源标注
	if has_valid_web and local_items:
		source_note = "资料来源：网页资料(主) + 本地文档(补充)"
	elif has_valid_web:
		source_note = "资料来源：网页资料"
	elif web_items and local_items:
		source_note = "资料来源：网页未获取有效学习资料，仅使用本地文档总结"
	elif web_items:
		source_note = "资料来源：网页未获取有效学习资料，无本地文档可用"
	else:
		source_note = "资料来源：本地文档"

	user_need = (
		f"【第一段：用户需求】\n"
		f"{user_input.strip() or '请根据提供资料进行复习总结。'}\n"
		f"（说明：用户在对话中提出上述需求，下面的文档才是生成备忘录的真正依据。）"
	)

	material_section = (
		f"【第二段：本地文档原文与工具返回原始资料（raw_text 完整原文）】\n"
		f"{source_note}\n"
		f"以下内容必须被完整阅读、不可丢弃、不可概括后忽略：\n\n"
		f"{combined_material}"
	)

	output_requirements = (
		"【第三段：输出要求】\n"
		"1. 你必须严格基于【第二段】中的原始资料进行总结，禁止只根据【第一段】用户提问作答；\n"
		"2. 完整阅读并吸收【第二段】中的所有资料，不得裁剪、不得遗漏；\n"
		"3. 资料优先级: 网页资料 > 本地文档。优先以网页资料为核心提炼考点，本地文档仅作补充；\n"
		"4. 如果【第二段】中包含\"无有效复习资料\"或\"未能提取到正文\"等提示, 说明网页无效, 必须在备忘录开头明确标注:「网页未获取有效学习资料，仅使用本地文档总结」；\n"
		"5. 必须在备忘录最开头标注【资料来源】, 严格按第二段给出的 source_note 原文照抄；\n"
		"6. 先给出核心结论或主题；\n"
		"7. 再按层级展开要点，删除重复和冗余内容；\n"
		"8. 保留最关键的考点、定义、结论和易混点；\n"
		"9. 使用简洁的中文列表或标题结构；\n"
		"10. 禁止输出工具调用 JSON / 工具名 / 函数签名, 拿到资料后直接提炼考点输出最终备忘录；\n"
		"11. 如果【第二段】资料与【第一段】需求无关，以【第二段】资料为准进行总结。"
	)
	user_content = "\n\n".join([user_need, material_section, output_requirements])
	messages = [
		{"role": "system", "content": system_prompt or "你是一个擅长总结和复习的助手。"},
		{
			"role": "user",
			"content": user_content,
		},
	]
	return await call_llm_api(messages)


async def main():
	print("[client] 读取 prompts.txt...")
	prompts = await read_prompts("prompts.txt")
	if prompts:
		print("[client] prompts 加载成功。\n")
	else:
		print("[client] prompts 为空或无法读取。\n")

	# 启动本地 mcp_server.py
	python = sys.executable or "python"
	server_path = os.path.join(os.path.dirname(__file__), "mcp_server.py")
	cmd = [python, server_path]
	client = MCPClient(cmd)
	print(f"[client] 启动 server: {cmd}")
	await client.start()

	# 拉取工具列表
	print("[client] 请求 list_tools...")
	tools_resp = await client.send_request("list_tools", {})
	print("[client] list_tools 返回:", tools_resp)

	# 简易交互：读取用户输入，判断调用哪个工具
	print("\n[client] 输入文本来触发工具调用，输入 exit 退出。示例：包含 '文档' 或 '网页' 的中文关键词。")

	collected_local = None
	collected_web = None

	while True:
		try:
			user = await asyncio.get_event_loop().run_in_executor(None, lambda: input("> ").strip())
		except EOFError:
			break

		if not user:
			continue
		if user.lower() in ("exit", "quit"):
			break

		try:
			selected_tools = choose_tools(user)
			if not selected_tools:
				print("[client] 未识别到需要调用的工具。")
				continue

			print(f"[client] 根据输入意图选择工具: {selected_tools}")
			tool_texts: List[tuple[str, str]] = []
			tool_results = []
			for tool_call in selected_tools:
				tool_name = tool_call.get("tool")
				tool_params = tool_call.get("params", {})
				try:
					resp = await client.send_request("call_tool", {"tool": tool_name, "params": tool_params})
					text = extract_tool_text(resp)
					if text:
						label = "本地文档" if tool_name == "read_local_file" else "网页内容"
						tool_texts.append((label, text))
						tool_results.append((tool_name, text))
				except Exception as e:
					print(f"[client] 工具调用失败 {tool_name}:", repr(e))

			if tool_texts:
				print("[client] 已收集工具返回内容，正在请求大模型生成精简复习备忘录...")
				try:
					memo = await build_review_memo(prompts, user, tool_texts)
					if memo and memo.strip():
						print("\n[client] 最终输出（模型生成）：\n")
						print(memo.strip())
					else:
						print("\n[client] 模型返回为空。")
				except Exception as e:
					print("[client] 大模型调用失败:", repr(e))
					print("[client] 请检查 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL 配置。")

		except Exception as e:
			print("[client] 处理异常:", repr(e))
			print(traceback.format_exc())

	print("[client] 退出，尝试停止 server...")
	await client.stop()
	print("[client] 完成.")


if __name__ == "__main__":
	try:
		asyncio.run(main())
	except KeyboardInterrupt:
		print("[client] keyboard interrupt, exit")



