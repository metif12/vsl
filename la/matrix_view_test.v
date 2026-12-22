module la

// sample_matrix builds an m x n matrix with distinct, exactly representable values.
fn sample_matrix(m int, n int) &Matrix[f64] {
	mut mat := Matrix.new[f64](m, n)
	for i in 0 .. m {
		for j in 0 .. n {
			mat.set(i, j, f64(i * 10 + j) + 0.25)
		}
	}
	return mat
}

// view_get reads an element and fails the test if the view rejects valid indices.
fn view_get(v &MatrixView[f64], i int, j int) f64 {
	return v.get(i, j) or { panic('unexpected view error: ${err.msg()}') }
}

// check_all_elements compares every element of a full view against Matrix.get.
fn check_all_elements(m int, n int) {
	mat := sample_matrix(m, n)
	view := mat.view()
	assert view.m == m
	assert view.n == n
	assert view.row_stride == n
	assert view.col_stride == 1
	for i in 0 .. m {
		for j in 0 .. n {
			assert view_get(view, i, j) == mat.get(i, j)
		}
	}
}

fn test_view_matches_matrix_square() {
	check_all_elements(4, 4)
}

fn test_view_matches_matrix_non_square() {
	check_all_elements(3, 7)
	check_all_elements(7, 3)
}

fn test_view_matches_matrix_single_row() {
	check_all_elements(1, 5)
}

fn test_view_matches_matrix_single_column() {
	check_all_elements(5, 1)
}

fn test_view_matches_matrix_single_element() {
	check_all_elements(1, 1)
}

fn test_view_is_zero_copy() {
	mat := sample_matrix(3, 4)
	view := mat.view()
	same_pointer := unsafe { view.data.data == mat.data.data }
	assert same_pointer
}

fn test_view_observes_matrix_mutation() {
	mut mat := Matrix.new[f64](3, 3)
	view := mat.view()
	mat.set(1, 2, 42.5)
	assert view_get(view, 1, 2) == 42.5
	mat.data[4] = -7.5
	assert view_get(view, 1, 1) == -7.5
}

fn test_sub_view_is_zero_copy() {
	mat := sample_matrix(4, 5)
	view := mat.view()
	sub := view.sub(2, 3, 2, 2) or { panic(err.msg()) }
	tail := mat.data[2 * 5 + 3..]
	same_pointer := unsafe { sub.data.data == tail.data }
	assert same_pointer
	assert sub.data.len == (2 - 1) * 5 + (2 - 1) * 1 + 1
}

fn test_transpose_is_zero_copy() {
	mat := sample_matrix(3, 5)
	view := mat.view()
	tr := view.transpose()
	same_pointer := unsafe { tr.data.data == view.data.data }
	assert same_pointer
}

fn test_transposed_view_matches_matrix() {
	mat := sample_matrix(3, 5)
	view := mat.view()
	tr := view.transpose()
	assert tr.m == 5
	assert tr.n == 3
	assert tr.row_stride == 1
	assert tr.col_stride == 5
	for i in 0 .. 5 {
		for j in 0 .. 3 {
			assert view_get(tr, i, j) == mat.get(j, i)
		}
	}
	back := tr.transpose()
	assert back.m == view.m
	assert back.n == view.n
	assert back.row_stride == view.row_stride
	assert back.col_stride == view.col_stride
	for i in 0 .. 3 {
		for j in 0 .. 5 {
			assert view_get(back, i, j) == mat.get(i, j)
		}
	}
}

fn test_row_view() {
	mat := sample_matrix(3, 4)
	view := mat.view()
	r := view.row(1) or { panic(err.msg()) }
	assert r.m == 1
	assert r.n == 4
	assert r.row_stride == 4
	assert r.col_stride == 1
	for j in 0 .. 4 {
		assert view_get(r, 0, j) == mat.get(1, j)
	}
}

fn test_col_view() {
	mat := sample_matrix(3, 4)
	view := mat.view()
	c := view.col(2) or { panic(err.msg()) }
	assert c.m == 3
	assert c.n == 1
	assert c.row_stride == 4
	assert c.col_stride == 1
	for i in 0 .. 3 {
		assert view_get(c, i, 0) == mat.get(i, 2)
	}
	offset := mat.data[2..]
	same_pointer := unsafe { c.data.data == offset.data }
	assert same_pointer
}

fn test_nested_sub_views() {
	mat := sample_matrix(5, 6)
	view := mat.view()
	outer := view.sub(1, 2, 4, 3) or { panic(err.msg()) }
	inner := outer.sub(1, 1, 2, 2) or { panic(err.msg()) }
	assert inner.m == 2
	assert inner.n == 2
	assert inner.row_stride == 6
	assert inner.col_stride == 1
	for i in 0 .. 2 {
		for j in 0 .. 2 {
			assert view_get(inner, i, j) == mat.get(2 + i, 3 + j)
		}
	}
}

fn test_sub_view_of_transpose() {
	mat := sample_matrix(4, 5)
	view := mat.view()
	tr := view.transpose()
	sub := tr.sub(1, 2, 3, 2) or { panic(err.msg()) }
	assert sub.row_stride == 1
	assert sub.col_stride == 5
	// sub(i, j) == tr(1 + i, 2 + j) == mat(2 + j, 1 + i)
	for i in 0 .. 3 {
		for j in 0 .. 2 {
			assert view_get(sub, i, j) == mat.get(2 + j, 1 + i)
		}
	}
}

fn test_data_of() {
	mat := sample_matrix(3, 4)
	view := mat.view()
	idx := view.data_of(2, 3) or { panic(err.msg()) }
	assert idx == 2 * 4 + 3
	tr := view.transpose()
	tidx := tr.data_of(3, 2) or { panic(err.msg()) }
	assert tidx == idx
	assert tr.data[tidx] == view.data[idx]
}

fn test_to_matrix_copies() {
	mat := sample_matrix(3, 4)
	view := mat.view()
	sub := view.sub(1, 1, 2, 2) or { panic(err.msg()) }
	copied := sub.to_matrix()
	assert copied.m == 2
	assert copied.n == 2
	for i in 0 .. 2 {
		for j in 0 .. 2 {
			assert copied.get(i, j) == mat.get(1 + i, 1 + j)
		}
	}
	mat.set(1, 1, -99.0)
	assert copied.get(0, 0) == 11.25
}

fn test_to_matrix_of_transpose() {
	mat := sample_matrix(2, 3)
	view := mat.view()
	tr := view.transpose()
	copied := tr.to_matrix()
	assert copied.m == 3
	assert copied.n == 2
	for i in 0 .. 3 {
		for j in 0 .. 2 {
			assert copied.get(i, j) == mat.get(j, i)
		}
	}
}

fn test_get_rejects_row_out_of_range() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	got := view.get(2, 0) or {
		assert err.msg().contains('row index 2')
		return
	}
	assert false, 'expected an error, got ${got}'
}

fn test_get_rejects_column_out_of_range() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	got := view.get(0, 2) or {
		assert err.msg().contains('column index 2')
		return
	}
	assert false, 'expected an error, got ${got}'
}

fn test_get_rejects_negative_row() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	got := view.get(-1, 0) or {
		assert err.msg().contains('row index -1')
		return
	}
	assert false, 'expected an error, got ${got}'
}

fn test_sub_rejects_zero_rows() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(0, 0, 0, 1) {
		assert false, 'expected an error for rm = 0'
	}
}

fn test_sub_rejects_zero_columns() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(0, 0, 1, 0) {
		assert false, 'expected an error for cn = 0'
	}
}

fn test_sub_rejects_row_overflow() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(1, 0, 2, 1) {
		assert false, 'expected an error for rows [1, 3) of 2'
	}
}

fn test_sub_rejects_column_overflow() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(0, 1, 1, 2) {
		assert false, 'expected an error for columns [1, 3) of 2'
	}
}

fn test_sub_rejects_negative_row_origin() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(-1, 0, 1, 1) {
		assert false, 'expected an error for r0 = -1'
	}
}

fn test_sub_rejects_negative_column_origin() {
	mat := sample_matrix(2, 2)
	view := mat.view()
	if _ := view.sub(0, -1, 1, 1) {
		assert false, 'expected an error for c0 = -1'
	}
}

fn test_row_rejects_out_of_range() {
	mat := sample_matrix(2, 3)
	view := mat.view()
	if _ := view.row(2) {
		assert false, 'expected an error for row 2 of 2'
	}
}

fn test_col_rejects_out_of_range() {
	mat := sample_matrix(2, 3)
	view := mat.view()
	if _ := view.col(3) {
		assert false, 'expected an error for column 3 of 3'
	}
}

fn test_data_of_rejects_out_of_range() {
	mat := sample_matrix(2, 3)
	view := mat.view()
	if _ := view.data_of(2, 0) {
		assert false, 'expected an error for row 2 of 2'
	}
}
