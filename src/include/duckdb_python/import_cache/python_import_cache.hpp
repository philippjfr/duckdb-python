
//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb_python/import_cache/python_import_cache.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb_python/nb/casters.hpp"
#include "duckdb.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb_python/import_cache/python_import_cache_modules.hpp"

namespace duckdb {

struct PythonImportCache {
public:
	explicit PythonImportCache() {
	}
	~PythonImportCache();

public:
	PyarrowCacheItem pyarrow;
	PandasCacheItem pandas;
	DatetimeCacheItem datetime;
	DecimalCacheItem decimal;
	IpythonCacheItem IPython;
	IpywidgetsCacheItem ipywidgets;
	NumpyCacheItem numpy;
	PathlibCacheItem pathlib;
	PolarsCacheItem polars;
	DuckdbCacheItem duckdb;
	TypesCacheItem types;
	TypingCacheItem typing;
	UuidCacheItem uuid;
	CollectionsCacheItem collections;
	ZoneinfoCacheItem zoneinfo;

public:
	//! Stores item in slot unless another thread stored one first, and returns what the slot holds. Python code is
	//! never run under the lock: a loser's object is dropped after it is released.
	nb::handle AddCache(std::atomic<PyObject *> &slot, nb::object item);

private:
	nb::ft_mutex lock;
	vector<nb::object> owned_objects;
};

} // namespace duckdb
