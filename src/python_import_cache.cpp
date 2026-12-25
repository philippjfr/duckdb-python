#include "duckdb_python/import_cache/python_import_cache.hpp"
#include "duckdb_python/import_cache/python_import_cache_item.hpp"
#include "duckdb/common/stack.hpp"
#include "duckdb_python/import_cache/importer.hpp"

namespace duckdb {

//===--------------------------------------------------------------------===//
// PythonImportCacheItem (SUPER CLASS)
//===--------------------------------------------------------------------===//

nb::handle PythonImportCacheItem::operator()(bool load) {
	if (IsLoaded()) {
		return object.load(std::memory_order_acquire);
	}
	stack<reference<PythonImportCacheItem>> hierarchy;

	optional_ptr<PythonImportCacheItem> item = this;
	while (item) {
		hierarchy.emplace(*item);
		item = item->parent;
	}
	return PythonImporter::Import(hierarchy, load);
}

bool PythonImportCacheItem::LoadSucceeded() const {
	return load_succeeded;
}

inline bool PythonImportCacheItem::IsLoaded() const {
	return object.load(std::memory_order_acquire) != nullptr;
}

void PythonImportCacheItem::Publish(PythonImportCache &cache, nb::object loaded) {
	cache.AddCache(object, std::move(loaded));
}

// Loading runs Python without a lock, so two threads can load the same item; the first to publish wins and the
// other's object is dropped. An item stays unloaded after a failed load, as it was.
void PythonImportCacheItem::LoadModule(PythonImportCache &cache) {
	try {
		DUCKDB_PY_ASSERT_GIL_HELD();
		Publish(cache, nb::module_::import_(name.c_str()));
		load_succeeded = true;
	} catch (nb::python_error &e) {
		if (IsRequired()) {
			throw InvalidInputException(
			    "Required module '%s' failed to import, due to the following Python exception:\n%s", name, e.what());
		}
		return;
	}
}

void PythonImportCacheItem::LoadAttribute(PythonImportCache &cache, nb::handle source) {
	if (nb::hasattr(source, name.c_str())) {
		Publish(cache, source.attr(name.c_str()));
	}
}

nb::handle PythonImportCacheItem::Load(PythonImportCache &cache, nb::handle source, bool load) {
	if (IsLoaded()) {
		return object.load(std::memory_order_acquire);
	}
	if (!load) {
		// Don't load the item if it's not already loaded
		return nullptr;
	}
	if (is_module) {
		LoadModule(cache);
	} else {
		LoadAttribute(cache, source);
	}
	return object.load(std::memory_order_acquire);
}

//===--------------------------------------------------------------------===//
// PythonImportCache (CONTAINER)
//===--------------------------------------------------------------------===//

PythonImportCache::~PythonImportCache() {
	try {
		nb::gil_scoped_acquire acquire;
		owned_objects.clear();
	} catch (...) { // NOLINT
	}
}

nb::handle PythonImportCache::AddCache(std::atomic<PyObject *> &slot, nb::object item) {
	nb::object loser;
	{
		nb::ft_lock_guard guard(lock);
		auto existing = slot.load(std::memory_order_relaxed);
		if (existing) {
			loser = std::move(item);
			return existing;
		}
		auto object_ptr = item.ptr();
		owned_objects.push_back(std::move(item));
		slot.store(object_ptr, std::memory_order_release);
		return object_ptr;
	}
}

} // namespace duckdb
