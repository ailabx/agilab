"""因子库元数据仓库

基于 SQLite 管理因子定义、版本快照和计算日志。
"""

import json
from pathlib import Path
from typing import List, Optional

from alphalab.config import SQLITE_DIR
from alphalab.data.storage import Storage

from .models import ComputeLog, FactorDef, FactorSource, FormulaType


class FactorRepository:
    """因子元数据仓库"""

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = db_path or (SQLITE_DIR / "metadata.db")
        self._storage = Storage(self._db_path)
        self._init_tables()

    def _init_tables(self):
        """初始化因子库相关表"""
        with self._storage.db as db:
            # 因子注册表
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS factor_registry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    formula_type TEXT NOT NULL,
                    formula TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'user',
                    category TEXT DEFAULT '未分类',
                    sub_category TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    dependencies TEXT DEFAULT '[]',
                    parameters TEXT DEFAULT '{}',
                    outputs TEXT DEFAULT '[]',
                    is_active INTEGER DEFAULT 1,
                    version INTEGER DEFAULT 1,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    extra TEXT DEFAULT '{}'
                )
                """
            )
            # 因子版本快照表
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS factor_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    factor_id INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    formula TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (factor_id) REFERENCES factor_registry(id)
                )
                """
            )
            # 计算日志表
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS factor_compute_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    factor_name TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    records INTEGER,
                    nan_ratio REAL,
                    coverage REAL,
                    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    finished_at TEXT,
                    error_message TEXT
                )
                """
            )

    # ----------------- 因子 CRUD -----------------

    def list_factors(
        self,
        source: Optional[FactorSource] = None,
        category: Optional[str] = None,
        active_only: bool = False,
        search: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> List[FactorDef]:
        """列出因子"""
        sql = "SELECT * FROM factor_registry WHERE 1=1"
        params: List = []
        if source is not None:
            sql += " AND source = ?"
            params.append(source.value)
        if category:
            sql += " AND category = ?"
            params.append(category)
        if active_only:
            sql += " AND is_active = 1"
        if search:
            sql += " AND (name LIKE ? OR display_name LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%"])
        sql += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._storage.db as db:
            rows = list(db.query(sql, params))
        return [FactorDef.from_record(dict(r)) for r in rows]

    def get_factor(self, name: str) -> Optional[FactorDef]:
        """按名称获取因子（name 不是主键，按字段查询）"""
        with self._storage.db as db:
            rows = list(db["factor_registry"].rows_where("name = ?", [name]))
        if not rows:
            return None
        return FactorDef.from_record(dict(rows[0]))

    def get_factor_by_id(self, factor_id: int) -> Optional[FactorDef]:
        with self._storage.db as db:
            row = db["factor_registry"].get(factor_id)
        if row is None:
            return None
        return FactorDef.from_record(dict(row))

    def create_factor(self, factor: FactorDef) -> FactorDef:
        """创建因子"""
        import json

        if self.get_factor(factor.name) is not None:
            raise ValueError(f"因子 {factor.name} 已存在")
        with self._storage.db as db:
            registry_table = db["factor_registry"]
            record = factor.to_record()
            # 移除 id，让 DB 自增
            record.pop("id", None)
            registry_table.insert(record)
            # 通过 name 重新获取 id（name 不是主键）
            rows = list(registry_table.rows_where("name = ?", [record["name"]]))
            new_id = rows[0]["id"]
            factor.id = new_id
            # 写入版本快照
            db["factor_versions"].insert(
                {
                    "factor_id": new_id,
                    "version": factor.version,
                    "formula": factor.formula,
                    "description": factor.description,
                }
            )
        return factor

    def update_factor(self, name: str, updates: dict) -> FactorDef:
        """更新因子，并自动快照版本"""
        factor = self.get_factor(name)
        if factor is None:
            raise ValueError(f"因子 {name} 不存在")

        # 预置因子禁止修改核心字段
        if factor.source == FactorSource.PRESET and any(k in updates for k in ("name", "formula")):
            raise ValueError("预置因子不能修改 name 或 formula，请复制后编辑")

        allowed = {
            "display_name",
            "formula_type",
            "formula",
            "category",
            "sub_category",
            "description",
            "dependencies",
            "parameters",
            "outputs",
            "is_active",
            "extra",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return factor

        # 处理 JSON 字段
        json_fields = {"dependencies", "parameters", "outputs", "extra"}
        for field in json_fields:
            if field in filtered:
                val = filtered[field]
                if isinstance(val, (list, dict)):
                    filtered[field] = json.dumps(val, ensure_ascii=False)

        # 如果修改了 formula，版本号 +1 并快照
        if "formula" in filtered and filtered["formula"] != factor.formula:
            factor.version += 1
            factor.formula = filtered["formula"]

        # 更新 is_active 时转换 bool -> int
        if "is_active" in filtered:
            filtered["is_active"] = 1 if filtered["is_active"] else 0

        filtered["version"] = factor.version
        filtered["updated_at"] = __import__("datetime").datetime.now().isoformat()

        with self._storage.db as db:
            # 按 name 字段更新（name 不是主键）
            sets = ", ".join([f"{k} = ?" for k in filtered.keys()])
            sql = f"UPDATE factor_registry SET {sets} WHERE name = ?"
            params = list(filtered.values()) + [name]
            db.execute(sql, params)
            # 如果公式变化，写版本快照
            if "formula" in updates:
                db["factor_versions"].insert(
                    {
                        "factor_id": factor.id,
                        "version": factor.version,
                        "formula": filtered["formula"],
                        "description": filtered.get("description", factor.description),
                    }
                )
        return self.get_factor(name)

    def delete_factor(self, name: str):
        """删除因子"""
        factor = self.get_factor(name)
        if factor is None:
            raise ValueError(f"因子 {name} 不存在")
        if factor.source == FactorSource.PRESET:
            raise ValueError("预置因子不能删除，只能禁用")
        with self._storage.db as db:
            db.execute("DELETE FROM factor_registry WHERE name = ?", [name])

    def copy_factor(self, name: str, new_name: str, new_display_name: Optional[str] = None) -> FactorDef:
        """复制因子"""
        factor = self.get_factor(name)
        if factor is None:
            raise ValueError(f"源因子 {name} 不存在")
        new_factor = FactorDef(
            name=new_name,
            display_name=new_display_name or f"{factor.display_name}_副本",
            formula_type=factor.formula_type,
            formula=factor.formula,
            source=FactorSource.USER,
            category=factor.category,
            sub_category=factor.sub_category,
            description=factor.description,
            dependencies=factor.dependencies,
            parameters=factor.parameters,
            outputs=[new_name],
            is_active=True,
            version=1,
        )
        return self.create_factor(new_factor)

    # ----------------- 预置同步 -----------------

    def sync_presets(self, presets: List[dict]) -> List[str]:
        """同步预置因子，DB 中已存在的不覆盖"""
        created = []
        for p in presets:
            name = p.get("name")
            if name is None:
                continue
            if self.get_factor(name) is not None:
                continue
            factor = FactorDef(
                name=name,
                display_name=p.get("display_name", name),
                formula_type=FormulaType(p.get("formula_type", "expression")),
                formula=p.get("formula", ""),
                source=FactorSource.PRESET,
                category=p.get("category", "未分类"),
                sub_category=p.get("sub_category", ""),
                description=p.get("description", ""),
                dependencies=p.get("dependencies", []),
                parameters=p.get("parameters", {}),
                outputs=p.get("outputs") or [name],
                is_active=p.get("is_active", True),
            )
            try:
                self.create_factor(factor)
                created.append(name)
            except Exception:
                # 已存在则跳过
                pass
        return created

    def list_categories(self) -> List[str]:
        """返回所有分类"""
        with self._storage.db as db:
            rows = db.execute(
                "SELECT DISTINCT category FROM factor_registry ORDER BY category"
            )
            return [r[0] for r in rows]

    # ----------------- 版本快照 -----------------

    def list_versions(self, name: str) -> List[dict]:
        factor = self.get_factor(name)
        if factor is None:
            return []
        with self._storage.db as db:
            rows = db["factor_versions"].rows_where(
                "factor_id = ? ORDER BY version DESC", [factor.id]
            )
            return [dict(r) for r in rows]

    # ----------------- 计算日志 -----------------

    def create_compute_log(self, factor_name: str, year: int) -> int:
        with self._storage.db as db:
            db["factor_compute_log"].insert(
                {
                    "factor_name": factor_name,
                    "year": year,
                    "status": "pending",
                }
            )
            # 通过 name+year+started_at 反查 id（简单做法）
            rows = list(
                db["factor_compute_log"].rows_where(
                    "factor_name = ? AND year = ? ORDER BY started_at DESC LIMIT 1",
                    [factor_name, year],
                )
            )
            return rows[0]["id"]

    def update_compute_log(self, log_id: int, **kwargs):
        # 移除 None 值，避免 SQL 绑定问题
        filtered = {k: v for k, v in kwargs.items() if v is not None}
        if not filtered:
            return
        with self._storage.db as db:
            sets = ", ".join([f"{k} = ?" for k in filtered.keys()])
            sql = f"UPDATE factor_compute_log SET {sets} WHERE id = ?"
            params = list(filtered.values()) + [log_id]
            db.execute(sql, params)

    def list_compute_logs(
        self, factor_name: Optional[str] = None, year: Optional[int] = None, limit: int = 100
    ) -> List[ComputeLog]:
        sql = "SELECT * FROM factor_compute_log WHERE 1=1"
        params: List = []
        if factor_name:
            sql += " AND factor_name = ?"
            params.append(factor_name)
        if year:
            sql += " AND year = ?"
            params.append(year)
        sql += " ORDER BY started_at DESC LIMIT ?"
        params.append(limit)
        with self._storage.db as db:
            rows = list(db.query(sql, params))
        return [
            ComputeLog(
                id=r["id"],
                factor_name=r["factor_name"],
                year=r["year"],
                status=r["status"],
                records=r["records"],
                nan_ratio=r["nan_ratio"],
                coverage=r["coverage"],
                started_at=r["started_at"],
                finished_at=r["finished_at"],
                error_message=r["error_message"],
            )
            for r in rows
        ]
