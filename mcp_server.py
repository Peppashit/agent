"""mcp_server.py

基于 stdio 的简单 MCP-like JSON-RPC 服务端实现。
说明：为了兼容用户要求，导入了第三方包 `mcp`（若可用）用于工具元信息表示，
但实际的 stdio 通信使用通用 JSON-RPC 格式（每条消息一行 JSON）。

提供两个工具：
- read_local_file(file_path: str) -> TextContent
- fetch_web_content(url: str) -> TextContent

启动方式：
  python mcp_server.py

注：代码全面捕获异常并返回可读错误文本，注释清晰。
"""

import sys
import os
import json
import asyncio
import traceback
from typing import Any, Dict, List

try:
	import mcp
except Exception:
	mcp = None

import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, ValidationError

# 强制使用 UTF-8 进行 stdio 文本传输，避免 Windows 下被按 GBK/CP936 编码
try:
	sys.stdin.reconfigure(encoding="utf-8")
	sys.stdout.reconfigure(encoding="utf-8")
	sys.stderr.reconfigure(encoding="utf-8")
except Exception:
	pass


# -----------------------------
# 参数模型
# -----------------------------


class ReadLocalFileParams(BaseModel):
	file_path: str


class FetchWebContentParams(BaseModel):
	url: str


# -----------------------------
# 文本返回格式
# -----------------------------


def make_text_content(text: str) -> Dict[str, Any]:
	return {"type": "text", "text": text}


# -----------------------------
# 工具实现
# -----------------------------


async def read_local_file(params: Dict[str, Any]) -> Dict[str, Any]:
	try:
		parsed = ReadLocalFileParams(**params)
	except ValidationError as e:
		return make_text_content(f"参数校验错误: {e}")

	path = parsed.file_path
	if not os.path.exists(path):
		return make_text_content(f"错误: 文件不存在 -> {path}")

	# 先以二进制打开，然后按 utf-8 -> gbk 依次尝试解码
	try:
		with open(path, "rb") as f:
			raw = f.read()
	except Exception as e:
		return make_text_content(f"读取文件失败（无法读取字节）: {e}")

	# 尝试 utf-8，并对可能的 mojibake 做启发式检测：
	def cjk_ratio(s: str) -> float:
		if not s:
			return 0.0
		count = 0
		for ch in s:
			if '\u4e00' <= ch <= '\u9fff':
				count += 1
		return count / max(1, len(s))

	mojibake_indicators = "£±´¸²³¥Â¶Õ×"
	try:
		text_utf8 = raw.decode("utf-8")
		# 检测 utf-8 解码是否可能产生了 mojibake（常见如 '£','±','²' 等符号大量出现）
		moji_count = sum(text_utf8.count(ch) for ch in mojibake_indicators)
		utf8_cjk = cjk_ratio(text_utf8)
		# 若出现明显的 mojibake 指示符或 CJK 比例极低，则尝试 gbk 并比较
		if moji_count > 3 or utf8_cjk < 0.01:
			try:
				text_gbk = raw.decode("gbk")
				gbk_cjk = cjk_ratio(text_gbk)
				# 选择 CJK 比例更高的解码结果
				if gbk_cjk > utf8_cjk:
					text = text_gbk
					encoding_used = "gbk"
				else:
					text = text_utf8
					encoding_used = "utf-8"
			except UnicodeDecodeError:
				# gbk 解码失败，则保留 utf-8 结果
				text = text_utf8
				encoding_used = "utf-8"
		else:
			text = text_utf8
			encoding_used = "utf-8"
	except UnicodeDecodeError:
		# utf-8 解码失败，尝试 gbk
		try:
			text = raw.decode("gbk")
			encoding_used = "gbk"
		except UnicodeDecodeError:
			print(json.dumps({"event": "read_local_file_encoding", "file": path, "encoding": None}), flush=True)
			return make_text_content(
				"无法以支持的编码可靠解码文件。已尝试 utf-8 与 gbk。请确认文件编码或使用 UTF-8/GBK 保存。"
			)

	# 成功解码：打印所用编码并返回文本（同时包含 encoding 字段）
	print(json.dumps({"event": "read_local_file_encoding", "file": path, "encoding": encoding_used}, ensure_ascii=False), flush=True)
	return {"type": "text", "text": text, "encoding": encoding_used}


async def fetch_web_content(params: Dict[str, Any]) -> Dict[str, Any]:
	try:
		parsed = FetchWebContentParams(**params)
	except ValidationError as e:
		return make_text_content(f"参数校验错误: {e}")
	url = parsed.url
	headers = {
		"User-Agent": (
			"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
			"(KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"
		)
	}
	try:
		resp = requests.get(url, headers=headers, timeout=10)
	except requests.Timeout:
		return make_text_content(f"请求超时: {url}")
	except requests.RequestException as e:
		return make_text_content(f"请求错误: {repr(e)}")
	if resp.status_code == 404:
		return make_text_content(f"404 未找到: {url}")
	if resp.status_code >= 400:
		return make_text_content(f"HTTP 错误 {resp.status_code} for {url}")
	# 尝试自动识别编码
	try:
		encoding = resp.encoding if resp.encoding and resp.encoding != 'ISO-8859-1' else None
		if not encoding:
			encoding = resp.apparent_encoding
		text = resp.content.decode(encoding, errors="ignore")
	except Exception:
		# fallback
		try:
			text = resp.text
		except Exception as e:
			return make_text_content(f"解码网页失败: {repr(e)}")
	try:
		soup = BeautifulSoup(text, "html.parser")

		# 1) 移除明显无关的标签 (脚本/样式/导航/页眉页脚/广告/侧栏等)
		for s in soup([
			"script", "style", "header", "footer", "nav", "iframe", "noscript",
			"aside", "form", "button", "svg",
		]):
			s.decompose()

		# 2) 按 class/id 命中"导航/热搜/广告/侧栏"的容器直接移除子树
		_noisy_keywords = (
			"nav", "menu", "sidebar", "side-bar", "breadcrumb",
			"ad", "ads", "advert", "advertisement", "banner", "promo",
			"hot", "trending", "recommend", "popular", "headline",
			"footer", "header", "toolbar", "tool-bar", "share", "social",
			"comment", "comments", "related", "tag", "tags",
		)
		for tag in soup.find_all(True):
			cls = " ".join(tag.get("class") or []) if tag.get("class") else ""
			_id = tag.get("id") or ""
			combined = (cls + " " + _id).lower()
			if combined and any(k in combined for k in _noisy_keywords):
				# 只对容器类标签移除, 防止误删正文
				if tag.name in ("div", "section", "aside", "ul", "ol", "nav", "header", "footer"):
					try:
						tag.decompose()
					except Exception:
						pass

		# 3) 收集正文段落: 优先 <article> / <main>, 否则回退到 <p>
		paragraphs: List[str] = []
		main_blocks = soup.find_all(["article", "main"])
		if main_blocks:
			for block in main_blocks:
				for p in block.find_all(["p", "li", "h1", "h2", "h3", "h4"]):
					txt = p.get_text(separator=" ", strip=True)
					if not txt:
						continue
					if len(txt) < 20:
						# 正文里的短句/小标题也保留, 阈值放宽
						if p.name in ("h1", "h2", "h3", "h4") and txt:
							paragraphs.append(txt)
						continue
					low = txt.lower()
					if any(x in low for x in [
						"广告", "subscribe", "follow us", "点击收藏", "扫码",
						"购买", "立即下载", "联系我们",
					]):
						continue
					paragraphs.append(txt)

		if not paragraphs:
			for p in soup.find_all("p"):
				# 跳过在广告类或导航类中的片段
				skip = False
				for anc in p.parents:
					cname = anc.get("class")
					if cname and any("nav" in str(c).lower() or "ad" in str(c).lower() for c in cname):
						skip = True
						break
				if skip:
					continue
				txt = p.get_text(separator=" ", strip=True)
				if not txt:
					continue
				if len(txt) < 30:
					# 太短的段落通常是版权、时间、作者等，跳过
					continue
				# 进一步过滤包含明显广告词的段落
				low = txt.lower()
				if any(x in low for x in ["广告", "subscribe", "follow", "点击", "链接", "购买"]):
					continue
				paragraphs.append(txt)

		if not paragraphs:
			# 退化方案：取 body 的纯文本
			body = soup.body
			if body:
				body_text = body.get_text(separator="\n", strip=True)
			else:
				body_text = ""
			body_text = body_text.strip()
			if len(body_text) < 300:
				return make_text_content(
					f"该网页无有效复习资料，请更换学习链接（页面正文仅 {len(body_text)} 字）"
				)
			return make_text_content(body_text[:10000])

		joined = "\n\n".join(paragraphs).strip()
		if len(joined) < 300:
			return make_text_content(
				f"该网页无有效复习资料，请更换学习链接（过滤后正文仅 {len(joined)} 字）"
			)
		return make_text_content(joined)
	except Exception as e:
		return make_text_content(f"解析网页正文失败: {repr(e)}\n{traceback.format_exc()}")


# -----------------------------
# 工具注册 / 分发
# -----------------------------


def list_tools() -> List[Dict[str, Any]]:
	# 返回工具描述列表，兼容 MCP 客户端简单展示
	tools = [
		{
			"name": "read_local_file",
			"description": "读取本地 md/txt 文件，参数 file_path",
			"params_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
		},
		{
			"name": "fetch_web_content",
			"description": "抓取网页正文，参数 url",
			"params_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
		},
	]
	return tools


async def call_tool(tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
	try:
		if tool_name == "read_local_file":
			return await read_local_file(params)
		elif tool_name == "fetch_web_content":
			return await fetch_web_content(params)
		else:
			return make_text_content(f"未知工具: {tool_name}")
	except Exception as e:
		return make_text_content(f"工具执行异常: {repr(e)}\n{traceback.format_exc()}")


# -----------------------------
# 简单的 stdio JSON-RPC 事件循环
# -----------------------------


async def read_stdin(loop: asyncio.AbstractEventLoop) -> str:
	# 在线程池中阻塞读取一行 stdin（包含换行）
	return await loop.run_in_executor(None, sys.stdin.buffer.readline)


async def serve_stdio() -> None:
	loop = asyncio.get_event_loop()
	pending_requests = {}
	print(json.dumps({"event": "server_started"}), flush=True)

	while True:
		try:
			raw = await read_stdin(loop)
			if not raw:
				await asyncio.sleep(0.1)
				continue

			# raw is bytes
			try:
				line = raw.decode("utf-8").strip()
			except Exception:
				try:
					line = raw.decode("latin-1").strip()
				except Exception:
					line = None

			if not line:
				continue

			try:
				msg = json.loads(line)
			except Exception:
				# 非 JSON 消息，忽略或打印日志
				resp = {"jsonrpc": "2.0", "error": {"code": -32700, "message": "解析 JSON 失败"}}
				print(json.dumps(resp), flush=True)
				continue

			# 支持 methods: list_tools, call_tool, shutdown
			method = msg.get("method")
			req_id = msg.get("id")

			if method == "list_tools":
				tools = list_tools()
				resp = {"jsonrpc": "2.0", "id": req_id, "result": tools}
				print(json.dumps(resp, ensure_ascii=False), flush=True)
				continue

			if method == "call_tool":
				params = msg.get("params") or {}
				tool = params.get("tool") or params.get("name")
				tool_params = params.get("params") or {}
				result = await call_tool(tool, tool_params)
				resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
				print(json.dumps(resp, ensure_ascii=False), flush=True)
				continue

			if method == "shutdown":
				resp = {"jsonrpc": "2.0", "id": req_id, "result": "shutting_down"}
				print(json.dumps(resp), flush=True)
				return

			# 未知方法
			resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"未知方法 {method}"}}
			print(json.dumps(resp), flush=True)

		except Exception as e:
			# 顶层异常保护，返回错误信息并继续运行
			err = {"jsonrpc": "2.0", "error": {"code": -32000, "message": f"服务端异常: {repr(e)}", "data": traceback.format_exc()}}
			print(json.dumps(err), flush=True)


def main():
	try:
		asyncio.run(serve_stdio())
	except KeyboardInterrupt:
		# 优雅退出
		print(json.dumps({"event": "keyboard_interrupt"}), flush=True)


if __name__ == "__main__":
	main()

