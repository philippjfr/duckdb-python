//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb_python/python_object_container.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb_python/nb/casters.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/common/helper.hpp"

namespace duckdb {

//! Every Python Object Must be created through our container
//! The Container ensures that the GIL is HOLD on Python Object Construction/Destruction/Modification
class PythonObjectContainer {
public:
	PythonObjectContainer() {
	}
	//! Moved only with the bind data that holds it, before any scan pushes, so the lock is not carried over
	PythonObjectContainer(PythonObjectContainer &&other) noexcept : py_obj(std::move(other.py_obj)) {
	}

	~PythonObjectContainer() {
		if (nb::detail::cleanup_guard guard {}) {
			py_obj.clear();
		} else {
			for (auto &obj : py_obj) {
				obj.release();
			}
		}
	}

	//! Keeps obj alive as long as the container and returns it. The threads of one scan push at once, which without
	//! the GIL needs the lock, and each gets back its own object rather than whichever was pushed last.
	PyObject *Push(nb::object &&obj) {
		nb::gil_scoped_acquire gil;
		auto ptr = obj.ptr();
		nb::ft_lock_guard guard(lock);
		py_obj.emplace_back(std::move(obj));
		return ptr;
	}

private:
	nb::ft_mutex lock;
	vector<nb::object> py_obj;
};
} // namespace duckdb
