"""
通用的HTTP客户端模块
为所有需要使用httpx的模块提供统一的客户端配置和方法
保持通用性，不与特定业务逻辑耦合
"""

from contextlib import asynccontextmanager
import json as jsonlib
from typing import Any, AsyncGenerator, Dict, Optional

import httpx

from config import get_proxy_config
from log import log


class HttpxClientManager:
    """通用HTTP客户端管理器"""

    async def get_client_kwargs(self, timeout: float = 30.0, **kwargs) -> Dict[str, Any]:
        """获取httpx客户端的通用配置参数"""
        client_kwargs = {"timeout": timeout, **kwargs}

        # 动态读取代理配置，支持热更新
        current_proxy_config = await get_proxy_config()
        if current_proxy_config:
            client_kwargs["proxy"] = current_proxy_config

        return client_kwargs

    @asynccontextmanager
    async def get_client(
        self, timeout: float = 30.0, **kwargs
    ) -> AsyncGenerator[httpx.AsyncClient, None]:
        """获取配置好的异步HTTP客户端"""
        client_kwargs = await self.get_client_kwargs(timeout=timeout, **kwargs)

        async with httpx.AsyncClient(**client_kwargs) as client:
            yield client

    @asynccontextmanager
    async def get_streaming_client(
        self, timeout: float = None, **kwargs
    ) -> AsyncGenerator[httpx.AsyncClient, None]:
        """获取用于流式请求的HTTP客户端（无超时限制）"""
        client_kwargs = await self.get_client_kwargs(timeout=timeout, **kwargs)

        # 创建独立的客户端实例用于流式处理
        client = httpx.AsyncClient(**client_kwargs)
        try:
            yield client
        finally:
            # 确保无论发生什么都关闭客户端
            try:
                await client.aclose()
            except Exception as e:
                log.warning(f"Error closing streaming client: {e}")


# 全局HTTP客户端管理器实例
http_client = HttpxClientManager()


def _is_gemini_generate_content_url(url: str) -> bool:
    """判断是否为 Gemini CLI 的非流式 generateContent 内部接口。"""
    return "/v1internal:generateContent" in url and "/v1internal:streamGenerateContent" not in url


def _merge_gemini_sse_payload(merged: Dict[str, Any], chunk: Dict[str, Any]) -> None:
    """将一个 Gemini streamGenerateContent SSE chunk 合并为非流式响应结构。"""
    # traceId 等顶层字段保留最后一次出现的值。
    for key, value in chunk.items():
        if key != "response":
            merged[key] = value

    incoming_response = chunk.get("response")
    if not isinstance(incoming_response, dict):
        return

    merged_response = merged.setdefault("response", {})

    for key, value in incoming_response.items():
        if key != "candidates":
            # usageMetadata / modelVersion / responseId / createTime 等以最后一个 chunk 为准。
            merged_response[key] = value
            continue

        if not isinstance(value, list):
            merged_response[key] = value
            continue

        merged_candidates = merged_response.setdefault("candidates", [])

        for position, candidate in enumerate(value):
            if not isinstance(candidate, dict):
                continue

            incoming_index = candidate.get("index", position)
            target = None

            for existing_position, existing in enumerate(merged_candidates):
                if not isinstance(existing, dict):
                    continue
                existing_index = existing.get("index", existing_position)
                if existing_index == incoming_index:
                    target = existing
                    break

            if target is None:
                target = {}
                if "index" in candidate:
                    target["index"] = candidate["index"]
                merged_candidates.append(target)

            for candidate_key, candidate_value in candidate.items():
                if candidate_key != "content":
                    # finishReason / safetyRatings / avgLogprobs 等保留最后值。
                    target[candidate_key] = candidate_value
                    continue

                if not isinstance(candidate_value, dict):
                    target[candidate_key] = candidate_value
                    continue

                target_content = target.setdefault("content", {})
                for content_key, content_value in candidate_value.items():
                    if content_key == "parts" and isinstance(content_value, list):
                        target_content.setdefault("parts", []).extend(content_value)
                    else:
                        target_content[content_key] = content_value


async def _post_gemini_via_sse_fallback(
    url: str,
    *,
    json: Any,
    headers: Optional[Dict[str, str]],
    **kwargs,
) -> httpx.Response:
    """
    当 generateContent 在返回响应头之前被远端断开时，改用 streamGenerateContent。

    上游仍走 SSE，但这里会收齐并聚合为普通 JSON httpx.Response，
    因此调用方仍然看到原本的“非流式”接口语义。
    """
    stream_url = url.replace(
        "/v1internal:generateContent",
        "/v1internal:streamGenerateContent?alt=sse",
        1,
    )
    request = httpx.Request("POST", url)

    async with http_client.get_streaming_client(timeout=None, **kwargs) as client:
        async with client.stream("POST", stream_url, json=json, headers=headers) as response:
            response_headers = dict(response.headers)
            response_headers.pop("content-encoding", None)
            response_headers.pop("content-length", None)

            if response.status_code != 200:
                content = await response.aread()
                return httpx.Response(
                    status_code=response.status_code,
                    content=content,
                    headers=response_headers,
                    request=request,
                )

            merged_payload: Dict[str, Any] = {}
            parsed_chunk_count = 0

            async for line in response.aiter_lines():
                if not line:
                    continue

                stripped = line.strip()
                if not stripped.startswith("data:"):
                    continue

                data = stripped[5:].strip()
                if not data or data == "[DONE]":
                    continue

                try:
                    chunk = jsonlib.loads(data)
                except jsonlib.JSONDecodeError as exc:
                    log.warning(f"[HTTP] SSE fallback 收到无法解析的 Gemini chunk: {exc}")
                    continue

                if not isinstance(chunk, dict):
                    continue

                _merge_gemini_sse_payload(merged_payload, chunk)
                parsed_chunk_count += 1

            if parsed_chunk_count == 0:
                raise httpx.RemoteProtocolError(
                    "Gemini SSE fallback completed without any parseable data chunks",
                    request=request,
                )

            content = jsonlib.dumps(
                merged_payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

            response_headers["content-type"] = "application/json; charset=UTF-8"

            return httpx.Response(
                status_code=200,
                content=content,
                headers=response_headers,
                request=request,
            )


# 通用的异步方法
async def get_async(
    url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 30.0, **kwargs
) -> httpx.Response:
    """通用异步GET请求"""
    async with http_client.get_client(timeout=timeout, **kwargs) as client:
        return await client.get(url, headers=headers)


async def post_async(
    url: str,
    data: Any = None,
    json: Any = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 900.0,
    **kwargs,
) -> httpx.Response:
    """通用异步POST请求"""
    try:
        async with http_client.get_client(timeout=timeout, **kwargs) as client:
            return await client.post(url, data=data, json=json, headers=headers)
    except httpx.RemoteProtocolError as exc:
        # Gemini 的长 thinking/search 非流式请求可能在返回任何响应头之前被
        # Google 前端或中间代理断开。此时增加 timeout 无效，因为不是客户端超时。
        # 对该接口自动降级为上游 SSE，再聚合回标准非流式 JSON。
        if not _is_gemini_generate_content_url(url) or json is None or data is not None:
            raise

        log.warning(
            "[HTTP] Gemini 非流式连接被远端提前断开，自动切换 SSE fallback: "
            f"{exc}"
        )

        try:
            return await _post_gemini_via_sse_fallback(
                url,
                json=json,
                headers=headers,
                **kwargs,
            )
        except Exception as fallback_exc:
            log.warning(f"[HTTP] Gemini SSE fallback 失败: {fallback_exc}")
            raise exc from fallback_exc


# 调试用：设为 True 时所有流式请求都返回 429
_MOCK_STREAM_429 = False

async def stream_post_async(
    url: str,
    body: Dict[str, Any],
    native: bool = False,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
):
    """流式异步POST请求"""
    if _MOCK_STREAM_429:
        from fastapi import Response
        import json
        log.warning(f"[MOCK] stream_post_async: 返回模拟429错误")
        yield Response(
            content=json.dumps({"error": {"code": 429, "message": "mock rate limit", "status": "RESOURCE_EXHAUSTED"}}),
            status_code=429,
        )
        return

    async with http_client.get_streaming_client(**kwargs) as client:
        async with client.stream("POST", url, json=body, headers=headers) as r:
            # 错误直接返回
            if r.status_code != 200:
                from fastapi import Response
                yield Response(await r.aread(), r.status_code, dict(r.headers))
                return

            # 如果native=True，直接返回bytes流
            if native:
                async for chunk in r.aiter_bytes():
                    yield chunk
            else:
                # 通过aiter_lines转化成str流返回
                async for line in r.aiter_lines():
                    yield line
