module la

import vsl.errors

// MatrixView is a read-only, zero-copy strided window into the data of a Matrix.
// The element (i, j) of the view is stored at data[i * row_stride + j * col_stride],
// where strides are counted in elements, not bytes. data[0] is the element (0, 0)
// of the view, so a view never copies or reorders the backing data.
// The fields are public for reading only: a MatrixView must not be mutated through
// data, since it aliases the storage of another Matrix or MatrixView.
pub struct MatrixView[T] {
pub:
	m          int
	n          int
	row_stride int
	col_stride int
	data       []T
}

// view returns a zero-copy, row-major view of the whole matrix.
// The view aliases the matrix data: changing the matrix changes the view.
pub fn (o &Matrix[T]) view() MatrixView[T] {
	return MatrixView[T]{
		m:          o.m
		n:          o.n
		row_stride: o.n
		col_stride: 1
		data:       o.data
	}
}

// sub returns a zero-copy view of the rm x cn window whose top-left element is (r0, c0).
// rm and cn must be positive and the window must fit inside this view.
pub fn (v &MatrixView[T]) sub(r0 int, c0 int, rm int, cn int) !MatrixView[T] {
	if rm < 1 || cn < 1 {
		return errors.error('sub-view sizes must be positive: rm=${rm}, cn=${cn}', .efailed)
	}
	if r0 < 0 || r0 + rm > v.m {
		return errors.error('row range [${r0}, ${r0 + rm}) out of bounds for ${v.m} rows', .efailed)
	}
	if c0 < 0 || c0 + cn > v.n {
		return errors.error('column range [${c0}, ${c0 + cn}) out of bounds for ${v.n} columns',
			.efailed)
	}
	offset := r0 * v.row_stride + c0 * v.col_stride
	span := (rm - 1) * v.row_stride + (cn - 1) * v.col_stride + 1
	return MatrixView[T]{
		m:          rm
		n:          cn
		row_stride: v.row_stride
		col_stride: v.col_stride
		data:       v.data[offset..offset + span]
	}
}

// row returns a zero-copy 1 x n view of row i.
pub fn (v &MatrixView[T]) row(i int) !MatrixView[T] {
	if i < 0 || i >= v.m {
		return errors.error('row index ${i} out of range [0, ${v.m})', .efailed)
	}
	return v.sub(i, 0, 1, v.n)!
}

// col returns a zero-copy m x 1 view of column j.
pub fn (v &MatrixView[T]) col(j int) !MatrixView[T] {
	if j < 0 || j >= v.n {
		return errors.error('column index ${j} out of range [0, ${v.n})', .efailed)
	}
	return v.sub(0, j, v.m, 1)!
}

// transpose returns a zero-copy view with rows and columns swapped.
// Only the dimensions and the strides change; the data is untouched.
pub fn (v &MatrixView[T]) transpose() MatrixView[T] {
	return MatrixView[T]{
		m:          v.n
		n:          v.m
		row_stride: v.col_stride
		col_stride: v.row_stride
		data:       v.data
	}
}

// get returns the element (i, j) of the view.
pub fn (v &MatrixView[T]) get(i int, j int) !T {
	if i < 0 || i >= v.m {
		return errors.error('row index ${i} out of range [0, ${v.m})', .efailed)
	}
	if j < 0 || j >= v.n {
		return errors.error('column index ${j} out of range [0, ${v.n})', .efailed)
	}
	return v.data[i * v.row_stride + j * v.col_stride]
}

// data_of returns the flat index into data of the element (i, j) of the view.
// It is the address a strided kernel needs: data[data_of(i, j)] == get(i, j).
pub fn (v &MatrixView[T]) data_of(i int, j int) !int {
	if i < 0 || i >= v.m {
		return errors.error('row index ${i} out of range [0, ${v.m})', .efailed)
	}
	if j < 0 || j >= v.n {
		return errors.error('column index ${j} out of range [0, ${v.n})', .efailed)
	}
	return i * v.row_stride + j * v.col_stride
}

// to_matrix copies the view into a new dense row-major Matrix.
// The result does not alias the view data.
pub fn (v &MatrixView[T]) to_matrix() &Matrix[T] {
	mut o := Matrix.new[T](v.m, v.n)
	for i in 0 .. v.m {
		for j in 0 .. v.n {
			o.data[i * v.n + j] = v.data[i * v.row_stride + j * v.col_stride]
		}
	}
	return o
}
