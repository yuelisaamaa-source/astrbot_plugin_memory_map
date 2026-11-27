# -*- coding: utf-8 -*-
"""记忆星图 / 记忆健康度

两件事：
1. 给模型一个工具 `memory_health`，让它能自查「哪条记忆快忘了」，必要时主动提起；
2. 在 WebUI 里注册一个页面（views/starmap），展示 3D 记忆星图 + 遗忘曲线。

星图页面由插件自带的 starmap_gen.py 生成，不是手写死的。
遗忘模型与生成器保持一致：
    R = e^(-t/S)
    S = 2.2 * (1 + 0.55*ln(1+召回次数)) * 领域系数
    半衰期 H = S * ln2
"""

import asyncio
import importlib.util
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent
from astrbot.api.event.filter import llm_tool
from astrbot.api.star import Context, Star, register

# 生成器与插件打包在一起，页面刷新时动态加载，改生成器不用重载插件
GENERATOR_PATH = Path(__file__).resolve().parent / "starmap_gen.py"
PAGE_PATH = Path(__file__).resolve().parent / "views" / "starmap" / "index.html"
BASE_STABILITY = 2.2
RECALL_GAIN = 0.55
DOMAIN_FACTOR = {
    "preferences": 1.6,
    "facts": 1.5,
    "context": 1.2,
    "events": 0.8,
}
DOMAIN_LABEL = {
    "preferences": "偏好",
    "facts": "事实",
    "context": "情境",
    "events": "事件",
}


def _data_dir() -> Path:
    """data/ 目录（本文件位于 data/plugins/astrbot_plugin_memory_map/）。"""
    return Path(__file__).resolve().parents[2]


def _parse_dt(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _clean_body(text: str) -> str:
    body = text or ""
    if "memory:" in body:
        body = body.split("memory:", 1)[1]
    return body.split("recall_when:")[0].strip().replace("\n", " ")


def _read_memories(kb_id: str) -> list[dict]:
    db = _data_dir() / "knowledge_base" / kb_id / "doc.db"
    if not db.is_file():
        raise FileNotFoundError(f"记忆库不存在: {db}")

    # 只读打开，避免和 bot 抢写锁
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute("SELECT text, metadata FROM documents").fetchall()
    finally:
        con.close()

    now = datetime.now(timezone.utc)
    out = []
    for text, meta_raw in rows:
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else (meta_raw or {})
        if meta.get("deprecated"):
            continue
        created = _parse_dt(meta.get("created_at")) or now
        last = _parse_dt(meta.get("last_recalled_at")) or created
        days = max((now - last).total_seconds() / 86400.0, 0.0)
        rc = int(meta.get("recall_count") or 0)
        dom = meta.get("domain") or "context"
        stability = BASE_STABILITY * (1 + RECALL_GAIN * math.log1p(rc)) * DOMAIN_FACTOR.get(dom, 1.0)
        out.append({
            "text": _clean_body(text),
            "rc": rc,
            "days": days,
            "dom": dom,
            "half": stability * math.log(2),
            "r": math.exp(-days / stability),
        })
    return out


@register(
    "astrbot_plugin_memory_map",
    "月璃",
    "记忆星图：让 bot 自查记忆衰减，并在 WebUI 展示 3D 星图与遗忘曲线",
    "1.1.0",
)
class MemoryMap(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        try:
            self.kb_id = (config or {}).get("kb_id") or ""
        except Exception:
            self.kb_id = ""
        if not self.kb_id:
            self.kb_id = self._autodetect_kb()

        # WebUI 页面右上角的刷新按钮 → 重新生成星图
        try:
            context.register_web_api(
                "astrbot_plugin_memory_map/rebuild",
                self.rebuild_page,
                ["POST"],
                "按最新记忆重新生成记忆星图页面",
            )
            logger.info("[memory_map] 已注册刷新接口")
        except Exception as e:
            logger.warning(f"[memory_map] 注册刷新接口失败: {e}")

    @staticmethod
    def _autodetect_kb() -> str:
        """未配置 kb_id 时自动选条目最多的知识库。"""
        kb_root = _data_dir() / "knowledge_base"
        best, best_n = "", -1
        try:
            for d in kb_root.iterdir():
                db = d / "doc.db"
                if not db.is_file():
                    continue
                try:
                    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=3)
                    n = con.execute("select count(*) from documents").fetchone()[0]
                    con.close()
                except Exception:  # noqa: BLE001
                    continue
                if n > best_n:
                    best, best_n = d.name, n
        except Exception:  # noqa: BLE001
            pass
        return best

    @staticmethod
    def _load_generator():
        """动态加载生成器，确保用的是磁盘上的最新版本。"""
        spec = importlib.util.spec_from_file_location("memory_starmap_gen", GENERATOR_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"加载生成器失败: {GENERATOR_PATH}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _kb_dir(self) -> str:
        """记忆库目录（生成器要的是目录，不是库 ID）。"""
        return str(_data_dir() / "knowledge_base" / self.kb_id)

    async def rebuild_page(self, **kwargs):
        """重新生成星图页面（同步 IO 丢到线程池，别堵事件循环）。"""
        try:
            mod = self._load_generator()
            html, stats = await asyncio.to_thread(mod.render_html, self._kb_dir())
        except Exception as e:
            logger.warning(f"[memory_map] 生成失败: {e}")
            return {"status": "error", "message": f"生成失败: {e}", "data": {}}

        try:
            PAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
            PAGE_PATH.write_text(html, encoding="utf-8")
        except Exception as e:
            logger.warning(f"[memory_map] 写入失败: {e}")
            return {"status": "error", "message": f"写入失败: {e}", "data": {}}

        logger.info(
            f"[memory_map] 页面已刷新：{stats['total']} 条记忆，"
            f"平均半衰期 {stats['avg_half']} 天"
        )
        return {"status": "ok", "message": "已重新生成", "data": {"stats": stats}}

    @llm_tool(name="memory_health")
    async def memory_health(self, event: AstrMessageEvent, count: int = 5):
        """查看自己记忆的健康度：哪些快忘了、哪些记得最牢。

        当你想知道「我是不是快忘掉某件事」、或者老板问起你记不记得什么、
        或者你想主动提一句「这条我快忘了，你再说一遍」时使用。

        Args:
            count(number): 列出多少条最脆弱的记忆，1 到 10，默认 5
        """
        try:
            count = max(1, min(int(count), 10))
        except (TypeError, ValueError):
            count = 5

        try:
            mem = _read_memories(self.kb_id)
        except Exception as e:
            logger.warning(f"[memory_map] 读取记忆库失败: {e}")
            return f"读不到记忆库：{e}"

        if not mem:
            return "记忆库是空的。"

        avg_half = sum(m["half"] for m in mem) / len(mem)
        fragile = [m for m in mem if m["half"] < 3]
        never = [m for m in mem if m["rc"] == 0]
        faded = [m for m in mem if m["r"] < 0.3]

        weak = sorted(mem, key=lambda m: m["half"])[:count]
        lines = [
            f"记忆 {len(mem)} 条 · 平均半衰期 {avg_half:.1f} 天 · "
            f"脆弱(半衰期<3天) {len(fragile)} 条 · 从未召回 {len(never)} 条 · 留存<30% {len(faded)} 条",
            f"最容易忘的 {len(weak)} 条：",
        ]
        for i, m in enumerate(weak, 1):
            dom = DOMAIN_LABEL.get(m["dom"], m["dom"])
            lines.append(
                f"{i}. {m['text'][:60]}"
                f"（{dom} · 召回 {m['rc']} 次 · {m['days']:.1f} 天前 · 半衰期 {m['half']:.1f} 天）"
            )
        lines.append("半衰期短 = 如果最近不再提起，很快就会掉到一半以下。")
        return "\n".join(lines)
