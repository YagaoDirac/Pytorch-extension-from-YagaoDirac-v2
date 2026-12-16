from typing import Literal
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from pytorch_yagaodirac_v2.Util import accumulative_mul, _bool_equal___0_as_false, all_False, \
        _tensor_equal, _tensor_shape_check, iota, is_list_int, _float_equal, \
        get_vector_length, \
        round_to_power_of_2, \
        _either_1_or_neg1
        

from pytorch_yagaodirac_v2.Random import rand_sign, random_standard_vector

#         iota, str_the_list


import random
import torch

def __DEBUG_ME__()->bool:
    return __name__ == "__main__"
def _line_():
    caller_s_frame = sys._getframe(1)
    caller_s_line_number = caller_s_frame.f_lineno
    assert caller_s_line_number is not None
    return caller_s_line_number#######






'''说实在，我还是看这个课才知道还可以这样解。
可能是一个纯粹的练习，没有任何的额外的用途的代码。'''












def _is_row_diagonally_dominant(input:torch.Tensor)->bool:
    assert input.shape.__len__() == 2
    assert input.shape[0] == input.shape[1]

    abs_of_input = input.abs()
    sum_of_row = abs_of_input.sum(dim=1)
    diagonal_abs = abs_of_input.diag()
    sum_of_other_elements = sum_of_row-diagonal_abs
    flag = diagonal_abs.gt(sum_of_other_elements)
    return bool(flag.all())
if "test" and __DEBUG_ME__() and False:
    def ____test____is_row_diagonally_dominant():
        mat = torch.tensor([[1.001, 1], 
                            [2,     2.001]])
        assert _is_row_diagonally_dominant(mat) == True
        for _ii in range(11):
            test_this_mat = mat*rand_sign(size=mat.shape)
            assert _is_row_diagonally_dominant(test_this_mat) == True
            pass

        mat = torch.tensor([[1.,    1], 
                            [1,     1]])
        assert _is_row_diagonally_dominant(mat) == False
        for _ii in range(11):
            test_this_mat = mat*rand_sign(size=mat.shape)
            assert _is_row_diagonally_dominant(test_this_mat) == False
            pass

        mat = torch.tensor([[2.1,   1,      1], 
                            [0.01,  0.021,  0.01], 
                            [1000,  1000,   2100], ])
        assert _is_row_diagonally_dominant(mat) == True
        assert _is_row_diagonally_dominant(mat.T) == False
        for _ii in range(11):
            test_this_mat = mat*rand_sign(size=mat.shape)
            assert _is_row_diagonally_dominant(test_this_mat) == True
            test_this_mat = mat.T*rand_sign(size=mat.shape)
            assert _is_row_diagonally_dominant(test_this_mat) == False
            pass


        return
    ____test____is_row_diagonally_dominant()
    pass












def calc_abs_error(input:torch.Tensor, base:torch.Tensor)->torch.Tensor:
    assert input.shape == base.shape
    return (input-base).abs()
if "test" and __DEBUG_ME__() and True:
    def ____test____calc_abs_error():
        assert _tensor_equal(calc_abs_error(torch.tensor([11., 2., 3.]), torch.tensor([11., 2., 3.1])), [0., 0., 0.1])
        assert _tensor_equal(calc_abs_error(torch.tensor([11., 2., 3.]), torch.tensor([11., 1.9, 3.])), [0., 0.1, 0.])
        return 
    ____test____calc_abs_error()
    pass






if "Jacobi method iteration to solve Ax = y, x is known." and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec = torch.tensor([2., 3.])
    A_mat = torch.tensor([  [5., 1.], 
                            [2., 6.]])
    y_vec = A_mat@answer_vec
    assert _tensor_shape_check(y_vec, dim)
    assert _tensor_equal(y_vec, [13., 22.])

    INIT_vec = torch.zeros_like(answer_vec)

    x_vec = INIT_vec.detach().clone()
    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    assert _tensor_equal(B_mat, [   [0.,  -1.], 
                                    [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    assert _tensor_equal(diagonal_element_of_A___d, [5., 6.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
                                                                        [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    assert _tensor_equal(B_mat, [   [0.,        -0.2], 
                                    [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    print(x_vec)
    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter
        x_side_error = calc_abs_error(x_vec, base=answer_vec)
        y_side_error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, x_side_error, y_side_error)
        pass

    pass#/test

if "Jacobi method iteration to solve  Ax = y, x is unknown." and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    A_mat = torch.tensor([  [5., 1.], 
                            [2., 6.]])
    y_vec = torch.tensor([13., 22.])
    assert _tensor_shape_check(y_vec, dim)

    INIT_vec = torch.zeros(size=[dim])

    x_vec = INIT_vec.detach().clone()
    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    assert _tensor_equal(B_mat, [   [0.,  -1.], 
                                    [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    assert _tensor_equal(diagonal_element_of_A___d, [5., 6.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
                                                                        [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    assert _tensor_equal(B_mat, [   [0.,        -0.2], 
                                    [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter
        _error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, _error)
        if _error.max()<0.0001:
            break
        pass

    pass#/test

if "simplified, but not very useful.    出题太保守了" and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)

    #  找一个很保守的方阵，作为出题。
    scaling_factor = 0.1
    _temp_random_vec = (torch.rand(size=[dim])+1.)*dim
    while True:
        A_mat = torch.randn(size=[dim, dim])
        A_mat[iota_of_dim, iota_of_dim] += _temp_random_vec*scaling_factor
        if _is_row_diagonally_dominant(A_mat):
            break
        # tail
        scaling_factor*= 1.2 + random.random()*0.3
        pass

    y_vec = torch.randn(size=[dim])
    assert _tensor_shape_check(y_vec, dim)


    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd

    y_in_iter = y_vec*reversed_diagonal_element_of_A___d

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    x_vec = torch.zeros(size=[dim])
    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter

        the_Ax_here = A_mat@x_vec
        #abs_error = calc_abs_error(the_Ax_here, base=y_vec)
        _error = the_Ax_here-y_vec
        print(x_vec, _error)
        if _error.abs().max()<0.0001:
            break
        pass
    print(A_mat)
    print(B_mat)

    pass#/test

if "基本的迭代法的收敛性边界，没发现什么规律。看看课再回来尝试一下。" and __DEBUG_ME__() and False:
    dim = 3
    iota_of_dim = iota(dim)

    B_mat = torch.empty(size=[dim,dim], dtype=torch.float32)
    B_mat.fill_(torch.nan)
    for ii in range(dim):
        _temp_vec = torch.randn(size=[dim-1])
        _the_abs_sum = _temp_vec.abs().sum()
        B_mat[ii, :dim-1] = _temp_vec/_the_abs_sum
        B_mat[ii, -1] = B_mat[ii, ii]
        B_mat[ii, ii] = 0.
        assert _tensor_equal(B_mat[ii].abs().sum(), [1.])
        pass
    assert B_mat[iota_of_dim, iota_of_dim].eq(0.).all()
    assert all_False(B_mat.isnan())



    
    # B_mat = torch.tensor([  [ 0.,  0.,  1.], 
    #                         [ 0.5, 0.,  0.5], 
    #                         [ 0.5, 0.5, 0.]]) * 0.99 # this converges.

    B_mat = torch.tensor([  [ 0.0000, -0.0528, -0.9472],
                            [ 0.6073,  0.0000, -0.3927],
                            [-0.4444, -0.5556,  0.0000]])  * 1.037# 1.035 converges   1.04 does not
    

    C_mat = B_mat.detach().clone()
    print(get_vector_length(C_mat))
    print(get_vector_length(C_mat.T))
    print(B_mat.svd().S)


    print(B_mat)

    accumulation = torch.eye(n=dim)
    _temp___B_power = torch.eye(n=dim)
    for ii in range(11151):
        _temp___B_power = B_mat@_temp___B_power # _temp___B_power@B_mat is exactly the same.

        accumulation += _temp___B_power
        if ii < 5 or ii%117 == 1:
            the_svd_obj = torch.svd(accumulation)
            print(f"{ii}    svd: {the_svd_obj.S}")# \n {the_svd_obj.U} \n {the_svd_obj.V}")
            pass
        pass
    pass#/test








    pass#/test

if "the condition for convergence is NOT vec_len(row)<=1.. It's something else." and __DEBUG_ME__() and False:
    dim = 3
    iota_of_dim = iota(dim)
    y_in_iter = torch.randn(size=[dim])

    B_mat = torch.empty(size=[dim,dim], dtype=torch.float32)
    B_mat.fill_(torch.nan)
    for ii in range(dim):
        B_mat[ii, :dim-1] = random_standard_vector(dim=dim-1)
        B_mat[ii, -1] = B_mat[ii, ii]
        B_mat[ii, ii] = 0.
        assert _tensor_equal(get_vector_length(B_mat[ii]), [1.])
        pass
    assert B_mat[iota_of_dim, iota_of_dim].eq(0.).all()
    assert all_False(B_mat.isnan())

    #B_mat*=1.1

    print(y_in_iter)
    print(B_mat)

    accumulation = y_in_iter.detach().clone()
    _temp___B_power = torch.eye(n=dim)
    for ii in range(51):
        _temp___B_power = B_mat@_temp___B_power
        _temp___B_power_mul_y_in_iter = _temp___B_power@y_in_iter
        #print(_temp___B_power, _temp___B_power_mul_y_in_iter, get_vector_length(_temp___B_power_mul_y_in_iter))

        accumulation += _temp___B_power_mul_y_in_iter
        # if ii < 10 or ii%5 == 1:
        #     print(f"{ii},  acc:  {accumulation},  len:  {get_vector_length(accumulation)}")
        #     pass
        pass
    print(f"acc:  {accumulation},  len:  {get_vector_length(accumulation)}")

    the_svd_obj = torch.svd(B_mat)
    print(f"svd: {the_svd_obj.S} \n {the_svd_obj.U} \n {the_svd_obj.V}")
    pass#/test

'''in some case this test also fails in a level.
tensor([-1.0008, -2.0488, -0.6630])
tensor([[ 0.0000, -0.3327, -0.6673],
        [-0.3185,  0.0000,  0.6815],
        [-0.4870,  0.5130,  0.0000]])
acc:  tensor([ 29.8369, -32.1384, -31.0837]),  len:  53.752352782808494
svd: tensor([1.0505, 0.6425, 0.3251]) 
'''
if "the condition for convergence is ???????????????????   row.abs().sum<=1.. It's something else." \
    and __DEBUG_ME__() and False:
    dim = 3
    iota_of_dim = iota(dim)
    y_in_iter = torch.randn(size=[dim])

    B_mat = torch.empty(size=[dim,dim], dtype=torch.float32)
    B_mat.fill_(torch.nan)
    for ii in range(dim):
        _temp_vec = torch.randn(size=[dim-1])
        _the_abs_sum = _temp_vec.abs().sum()
        B_mat[ii, :dim-1] = _temp_vec/_the_abs_sum
        B_mat[ii, -1] = B_mat[ii, ii]
        B_mat[ii, ii] = 0.
        assert _tensor_equal(B_mat[ii].abs().sum(), [1.])
        pass
    assert B_mat[iota_of_dim, iota_of_dim].eq(0.).all()
    assert all_False(B_mat.isnan())

    #B_mat*=1.1

    print(y_in_iter)
    print(B_mat)

    accumulation = y_in_iter.detach().clone()
    _temp___B_power = torch.eye(n=dim)
    for ii in range(51):
        _temp___B_power = B_mat@_temp___B_power
        _temp___B_power_mul_y_in_iter = _temp___B_power@y_in_iter
        #print(_temp___B_power, _temp___B_power_mul_y_in_iter, get_vector_length(_temp___B_power_mul_y_in_iter))

        accumulation += _temp___B_power_mul_y_in_iter
        # if ii < 10 or ii%5 == 1:
        #     print(f"{ii},  acc:  {accumulation},  len:  {get_vector_length(accumulation)}")
        #     pass
        pass
    print(f"acc:  {accumulation},  len:  {get_vector_length(accumulation)}")

    the_svd_obj = torch.svd(B_mat)
    print(f"svd: {the_svd_obj.S} \n {the_svd_obj.U} \n {the_svd_obj.V}")
    pass#/test

if "test the condition for convergance,      然后就写到上面去了" and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)

    scaling_factor = 0.1
    _temp_random_vec = (torch.rand(size=[dim])+1.)*dim
    # while True:
    #     A_mat = torch.randn(size=[dim, dim])
    #     A_mat[iota_of_dim, iota_of_dim] += _temp_random_vec*scaling_factor
    #     if _is_row_diagonally_dominant(A_mat):
    #         break
    #     # tail
    #     scaling_factor*= 1.2 + random.random()*0.3
    #     pass
    A_mat = torch.randn(size=[dim, dim])
    A_mat[iota_of_dim, iota_of_dim] += _temp_random_vec*scaling_factor


    y_vec = torch.randn(size=[dim])
    assert _tensor_shape_check(y_vec, dim)


    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd

    y_in_iter = y_vec*reversed_diagonal_element_of_A___d

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    x_vec = torch.zeros(size=[dim])
    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter

        the_Ax_here = A_mat@x_vec
        #abs_error = calc_abs_error(the_Ax_here, base=y_vec)
        _error = the_Ax_here-y_vec
        print(f"{x_vec}  x / err {_error}")
        if _error.abs().max()<0.0001:
            break
        pass
    print(A_mat)
    print(B_mat)
    print()
    _temp___B_power = torch.eye(n=dim)
    for ii in range(4):
        _temp___B_power = B_mat@_temp___B_power
        _temp___B_power_mul_y_in_iter = _temp___B_power@y_in_iter
        print(_temp___B_power, _temp___B_power_mul_y_in_iter, get_vector_length(_temp___B_power_mul_y_in_iter))
        print(ii)
        pass
    the_svd_obj = torch.svd(B_mat)
    print(f"svd: {the_svd_obj.S}  {the_svd_obj.U}  {the_svd_obj.V}")
    pass#/test











if "G-S method to solve Ax = y, x is known.        稍微快一些的那个版本。" and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec = torch.tensor([2., 3.])
    A_mat = torch.tensor([  [5., 1.], 
                            [2., 6.]])
    y_vec = A_mat@answer_vec
    assert _tensor_shape_check(y_vec, dim)
    assert _tensor_equal(y_vec, [13., 22.])

    INIT_vec = torch.zeros_like(answer_vec)

    x_vec = INIT_vec.detach().clone()
    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    assert _tensor_equal(B_mat, [   [0.,  -1.], 
                                    [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    assert _tensor_equal(diagonal_element_of_A___d, [5., 6.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
                                                                        [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    assert _tensor_equal(B_mat, [   [0.,        -0.2], 
                                    [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    print(x_vec)
    for _ii in range(9):
        x_vec[0] = B_mat[0]@x_vec + y_in_iter[0]   #  first element is updated first.
        x_vec[1] = B_mat[1]@x_vec + y_in_iter[1]   #  then the second one.

        x_side_error = calc_abs_error(x_vec, base=answer_vec)
        y_side_error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, x_side_error, y_side_error)
        pass

    pass#/test

if "G-S method to solve Ax = y, x is unknown.        稍微快一些的那个版本。" and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    A_mat = torch.tensor([  [5., 1.], 
                            [2., 6.]])
    y_vec = torch.tensor([13., 22.])
    assert _tensor_shape_check(y_vec, dim)


    x_vec = torch.zeros_like(y_vec)
    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    assert _tensor_equal(B_mat, [   [0.,  -1.], 
                                    [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    assert _tensor_equal(diagonal_element_of_A___d, [5., 6.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
                                                                        [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    assert _tensor_equal(B_mat, [   [0.,        -0.2], 
                                    [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    print(x_vec)
    for _ii in range(9):
        for ii_dim in range(dim):
            x_vec[ii_dim] = B_mat[ii_dim]@x_vec + y_in_iter[ii_dim]  
            pass

        _error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, _error)
        pass

    pass#/test

'''although it's math ly faster, but I don't believe it's faster on computers.'''
if "G-S and Jacobi to solve the same thing.       G-S is really faster than the Jacobi ver. but not always." \
    and __DEBUG_ME__() and False:
    dim = 11
    iota_of_dim = iota(dim)

    A_mat = torch.randn(size=[dim, dim])
    A_mat[iota_of_dim, iota_of_dim] += (torch.rand(size=[dim]) + dim/4)*A_mat[iota_of_dim, iota_of_dim]/A_mat[iota_of_dim, iota_of_dim].abs()
    y_vec = torch.randn(size=[dim])


    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])

    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    print(A_mat)
    print(y_vec)
    x_vec = torch.zeros_like(y_vec)
    for ii in range(133):
        for ii_dim in range(dim):
            x_vec[ii_dim] = B_mat[ii_dim]@x_vec + y_in_iter[ii_dim]   #   is this one actually faster???
            pass

        #if ii <6 or ii%15 == 1:
        _error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(f"{ii}    {x_vec},    {_error}")
        if _error.abs().max()<0.00001:
            break
        if _error.isnan().any() or _error.isinf().any():
            break
        pass
    print()
    x_vec = torch.zeros_like(y_vec)
    for ii in range(133):
        x_vec = B_mat@x_vec + y_in_iter#      comparing to the normal method.

        #if ii <6 or ii%15 == 1:
        _error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(f"{ii}    {x_vec},    {_error}")
        if _error.abs().max()<0.00001:
            break
        if _error.isnan().any() or _error.isinf().any():
            break
        pass      

    pass#/test












'''
# 不存在改一个元素只影响一个本征值的说法。
# 改前改个出来的本征值全部都不一样。
# 至于是不是影响的总量加起来有什么说法，暂时先不管了。
dim = 3
iota_of_dim = iota(dim)
aa = torch.randn(size=[dim, dim])
aa = aa + aa.T.detach()
aa[iota_of_dim, iota_of_dim] = aa[iota_of_dim, iota_of_dim].abs()+1.
old_eigen = torch.linalg.eig(aa)
print(old_eigen)

aa[0,0]+=1.
new_eigen = torch.linalg.eig(aa)
print(new_eigen)
'''






'''发现一个问题，好像不用做adaptive，直接找抛物线的顶点就完事了。所以这3个测试姑且算备份。'''
if "maybe my method." and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec___d = torch.tensor([2., 3.])
    A_mat___d_d = torch.tensor([  [5., 1.], 
                            [4., 12.]])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = A_mat___d_d@answer_vec___d
    assert _tensor_shape_check(y_vec___d, dim)
    assert _tensor_equal(y_vec___d, [13., 44.])

    #  adaptive.
    #  adaptive.
    _temp__rough_len_of__A_mat___d = get_vector_length(A_mat___d_d).to(A_mat___d_d.dtype)
    assert _tensor_equal(_temp__rough_len_of__A_mat___d, [5.0990, 6.3246*2])# 5,1 into 5.0990
    import math
    _temp__rough_len_of__A_mat___d = round_to_power_of_2(_temp__rough_len_of__A_mat___d/math.sqrt(dim))
    assert _tensor_equal(_temp__rough_len_of__A_mat___d, [4., 8])
    _temp__rough_len_of__A_mat___d_EXPANDd = _temp__rough_len_of__A_mat___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(_temp__rough_len_of__A_mat___d_EXPANDd, [[4., 4], [8., 8]])
    A_mat_adapted___d_d = A_mat___d_d/_temp__rough_len_of__A_mat___d_EXPANDd
    del _temp__rough_len_of__A_mat___d_EXPANDd
    assert _tensor_equal(A_mat_adapted___d_d, [ [5./4,  1./4], 
                                                [4./8, 12./8]])
    assert _tensor_equal(A_mat_adapted___d_d, [ [1.25,  0.25], 
                                                [0.5,   1.5]])
    y_vec___over___rough_len_of__A_mat_____d = y_vec___d/_temp__rough_len_of__A_mat___d
    assert _tensor_equal(y_vec___over___rough_len_of__A_mat_____d, [13./4, 44./8])
    assert _tensor_equal(y_vec___over___rough_len_of__A_mat_____d, [3.25, 5.5])
    del _temp__rough_len_of__A_mat___d

    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = get_vector_length(y_vec___over___rough_len_of__A_mat_____d)
    assert _tensor_equal(_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s, [6.3885])
    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = \
            round_to_power_of_2(_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s)
    assert _tensor_equal(_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s, [8.])
    y_vec_adapted___d = y_vec___over___rough_len_of__A_mat_____d/_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    assert _tensor_equal(y_vec_adapted___d, [3.25/8, 5.5/8])
    assert _tensor_equal(y_vec_adapted___d, [0.4063, 0.6875])
    del y_vec___over___rough_len_of__A_mat_____d
    stored_len_of__answer_vec___s = _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    del _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s


    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat_adapted___d_d*A_mat_adapted___d_d).sum(dim = 1)
    assert _tensor_equal(A_mat_adapted___d_d, [   [1.25,  0.25], 
                                            [0.5,   1.5]])
    assert _tensor_equal(_temp__ercixiang___d, [1.25*1.25+0.25*0.25,   0.5*0.5+1.5*1.5])
    assert _tensor_equal(_temp__ercixiang___d, [1.625,                 2.5])
    assert _tensor_shape_check(_temp__ercixiang___d, dim)
    _temp__yicixiang___d = A_mat_adapted___d_d[iota_of_dim, iota_of_dim]
    assert _tensor_equal(_temp__yicixiang___d, [1.25, 1.5])
    assert _tensor_shape_check(_temp__yicixiang___d, dim)
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    assert _tensor_equal(inverse_of_a___d, [-1.25/1.625, -1.5/2.5])
    assert _tensor_equal(inverse_of_a___d, [-0.7692,     -0.6 ])
    assert _tensor_shape_check(inverse_of_a___d, dim)
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    assert _tensor_equal(the_a___d, [-1.625/1.25, -2.5/1.5])
    assert _tensor_equal(the_a___d, [-1.3, -1.6667])
    assert _tensor_equal(inverse_of_a___d*the_a___d, torch.ones(size=[dim]))
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat_adapted___d_d.detach().clone()
    assert _tensor_equal(A_mat_adapted___d_d, [ [1.25,  0.25], 
                                                [0.5,   1.5]])
    assert _tensor_equal(mat_for_iter___d_d, [[1.25,  0.25], 
                                        [0.5,   1.5]])
    del A_mat_adapted___d_d
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    assert _tensor_equal(mat_for_iter___d_d, [[1.25-1.3,  0.25], 
                                        [0.5,   1.5-1.6667]])
    assert _tensor_equal(mat_for_iter___d_d, [[-0.05, 0.25], 
                                        [0.5,   -0.1667]])
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(inverse_of_a___d_EXPANDd, [[-0.7692,   -0.7692,], 
                                                    [-0.6,      -0.6,   ]])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd
    assert _tensor_equal(mat_for_iter___d_d, [  [-0.05*-0.7692,  0.25*-0.7692], 
                                                [0.5*-0.6,      -0.1667*-0.6]])
    assert _tensor_equal(mat_for_iter___d_d, [  [0.0385,   -0.1923], 
                                                [-0.3,      0.1]])

    y_over_a___d = y_vec_adapted___d * inverse_of_a___d
    assert _tensor_equal(y_vec_adapted___d, [0.4063, 0.6875])
    assert _tensor_equal(inverse_of_a___d,  [-0.7692,     -0.6 ])
    assert _tensor_equal(y_over_a___d, [0.4063*-0.7692, 0.6875*-0.6])    
    assert _tensor_equal(y_over_a___d, [-0.3125,        -0.4125])    
    del y_vec_adapted___d
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd



    x_vec__needs_recover___d = torch.zeros(size=[dim])
    print(x_vec__needs_recover___d)
    for _ii in range(15):
        x_vec__needs_recover___d = mat_for_iter___d_d@x_vec__needs_recover___d - y_over_a___d
        x_vec = x_vec__needs_recover___d*stored_len_of__answer_vec___s
        
        x_side_error = calc_abs_error(x_vec, base=answer_vec___d)
        y_side_error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
        print(x_vec, x_side_error, y_side_error)
        pass
    assert _tensor_equal(x_vec, answer_vec___d)

    pass#/test

if "my method.      simplified." and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    A_mat___d_d = torch.tensor([[5., 1.], 
                                [4., 12.]])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = torch.tensor([13., 44.])


    #  adaptive.
    #  adaptive.
    _temp__rough_len_of__A_mat___d = get_vector_length(A_mat___d_d).to(A_mat___d_d.dtype)
    import math
    _temp__rough_len_of__A_mat___d = round_to_power_of_2(_temp__rough_len_of__A_mat___d/math.sqrt(dim))
    _temp__rough_len_of__A_mat___d_EXPANDd = _temp__rough_len_of__A_mat___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    A_mat_adapted___d_d = A_mat___d_d/_temp__rough_len_of__A_mat___d_EXPANDd
    del _temp__rough_len_of__A_mat___d_EXPANDd
    y_vec___over___rough_len_of__A_mat_____d = y_vec___d/_temp__rough_len_of__A_mat___d
    del _temp__rough_len_of__A_mat___d

    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = get_vector_length(y_vec___over___rough_len_of__A_mat_____d)
    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = \
            round_to_power_of_2(_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s)
    y_vec_adapted___d = y_vec___over___rough_len_of__A_mat_____d/_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    del y_vec___over___rough_len_of__A_mat_____d
    stored_len_of__answer_vec___s = _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    del _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s


    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat_adapted___d_d*A_mat_adapted___d_d).sum(dim = 1)
    _temp__yicixiang___d = A_mat_adapted___d_d[iota_of_dim, iota_of_dim]
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat_adapted___d_d.detach().clone()
    del A_mat_adapted___d_d
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd

    y_over_a___d = y_vec_adapted___d * inverse_of_a___d
    del y_vec_adapted___d
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd



    x_vec__needs_recover___d = torch.zeros(size=[dim])
    print(x_vec__needs_recover___d)
    for _ii in range(15):
        x_vec__needs_recover___d = mat_for_iter___d_d@x_vec__needs_recover___d - y_over_a___d
        x_vec = x_vec__needs_recover___d*stored_len_of__answer_vec___s
        
        _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
        print(x_vec, _error)
        pass
    assert _error.max().lt(0.0001)

    pass#/test

if "my method.      simplified." and __DEBUG_ME__() and False:
    dim = 4
    iota_of_dim = iota(dim)
    A_mat___d_d = torch.randn(size=[dim, dim])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = torch.randn(size=[dim])


    #  adaptive.
    #  adaptive.
    _temp__rough_len_of__A_mat___d = get_vector_length(A_mat___d_d).to(A_mat___d_d.dtype)
    import math
    _temp__rough_len_of__A_mat___d = round_to_power_of_2(_temp__rough_len_of__A_mat___d/math.sqrt(dim))
    _temp__rough_len_of__A_mat___d_EXPANDd = _temp__rough_len_of__A_mat___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    A_mat_adapted___d_d = A_mat___d_d/_temp__rough_len_of__A_mat___d_EXPANDd
    del _temp__rough_len_of__A_mat___d_EXPANDd
    y_vec___over___rough_len_of__A_mat_____d = y_vec___d/_temp__rough_len_of__A_mat___d
    del _temp__rough_len_of__A_mat___d

    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = get_vector_length(y_vec___over___rough_len_of__A_mat_____d)
    _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s = \
            round_to_power_of_2(_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s)
    y_vec_adapted___d = y_vec___over___rough_len_of__A_mat_____d/_temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    del y_vec___over___rough_len_of__A_mat_____d
    stored_len_of__answer_vec___s = _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s
    del _temp__stored_len_of__y_vec___over___stored_len_of__A_mat_____s


    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat_adapted___d_d*A_mat_adapted___d_d).sum(dim = 1)
    _temp__yicixiang___d = A_mat_adapted___d_d[iota_of_dim, iota_of_dim]
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat_adapted___d_d.detach().clone()
    del A_mat_adapted___d_d
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd

    y_over_a___d = y_vec_adapted___d * inverse_of_a___d
    del y_vec_adapted___d
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd



    x_vec__needs_recover___d = torch.zeros(size=[dim])
    print(x_vec__needs_recover___d)
    for ii in range(115):
        x_vec__needs_recover___d = mat_for_iter___d_d@x_vec__needs_recover___d - y_over_a___d
        x_vec = x_vec__needs_recover___d*stored_len_of__answer_vec___s
        if ii <6 or ii%16 == 1:
            _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
            print(x_vec, _error)
            pass
        pass
    A_mat___d_d
    _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
    assert _error.max().lt(0.0001)

    pass#/test



'''I don't want to test this method anymore.
My method is basically, let's say the first equation in the system
a11x1 + a12x2 + a13x3 + ... == y1
move y1 to left
plus bx1 on both sides
(a11+b)x1 + a12x2 + a13x3 + ... - y1 == bx1
div b
(a11/b+1)x1 + (a12/b)x2 + (a13/b)x3 + ... - y1/b == x1
this is the formula for the iteration.
The matrix is 
a11/b+1, a12/b, a13/b, ...     . No y1/b in it.
When the row vectors in this matrix have the smallest length, this method trends to converge.
The vector_length is sqrt(sum(vec*vec)). When it's smallest, the sum(vec*vec) is also smallest.
sum(vec*vec) == (a11/b+1)^2 + (a12/b)^2 + (a13/b)^2 + ...
let's say c == 1/b then
sum(vec*vec) == (a11*c+1)^2 + (a12*c)^2  + (a13*c)^2  + ...
== a11^2*c^2 + 2a11*c + 1   +  a12^2*c^2 +  a13^2*c^2 + ...
== a11^2*c^2 + a12^2*c^2 + a13^2*c^2 + ... + 2a11*c + 1  
== (a11^2 + a12^2 + a13^2 + ... )*c^2 + 2a11*c + 1  
Now, calc the x axis of the vertex of parabola. THe formula is something like -b/2a, but not the a and b in this note.
vertex_of_parabola == - (2*a11) / 2* (a11^2 + a12^2 + a13^2 + ... )
== -(a11) / (a11^2 + a12^2 + a13^2 + ... )
When c == -(a11) / (a11^2 + a12^2 + a13^2 + ... ), this method can adapt to most cases.
At that time, b == - (a11^2 + a12^2 + a13^2 + ... ) / (a11)

Notice, this b and c are only for the first equation. 
In this note, they are for the a1i row.
'''

# 1w后续。现在这个方法可能牺牲了一部分的优化速率，后面用迭代动力学给优化一下。
# 但是其实也没什么必要了，毕竟高斯消元法解决一切问题。如果计算量超过了高斯消元，这些巧解也就没有什么用了。


# 1w 突然发现好像根本一个自适应都不需要，直接找抛物线的顶点，直接就可以迭代了。
# 虽然可能排序还是需要的。加上排序过程中可能会有一些行变换。











'''all these adaptive tricks are not needed....'''
if "maybe my method." and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec___d = torch.tensor([2., 3.])
    A_mat___d_d = torch.tensor([[5., 1.], 
                                [4., 12.]])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = A_mat___d_d@answer_vec___d
    assert _tensor_shape_check(y_vec___d, dim)
    assert _tensor_equal(y_vec___d, [13., 44.])

    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat___d_d*A_mat___d_d).sum(dim = 1)
    assert _tensor_equal(A_mat___d_d, [ [5., 1.], 
                                        [4., 12.]])
    assert _tensor_equal(_temp__ercixiang___d, [26., 160.])
    assert _tensor_shape_check(_temp__ercixiang___d, dim)
    _temp__yicixiang___d = A_mat___d_d[iota_of_dim, iota_of_dim]
    assert _tensor_equal(_temp__yicixiang___d, [5., 12.])
    assert _tensor_shape_check(_temp__yicixiang___d, dim)
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    assert _tensor_equal(inverse_of_a___d, [-5/26, -12/160])
    assert _tensor_equal(inverse_of_a___d, [-0.1923, -0.075])
    assert _tensor_shape_check(inverse_of_a___d, dim)
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    assert _tensor_equal(the_a___d, [-26/5, -160/12])
    assert _tensor_equal(the_a___d, [-5.2,  -13.3333])
    assert _tensor_equal(inverse_of_a___d*the_a___d, torch.ones(size=[dim]))
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat___d_d.detach().clone()
    assert _tensor_equal(A_mat___d_d, [ [5., 1.], 
                                        [4., 12.]])
    assert _tensor_equal(mat_for_iter___d_d, [  [5., 1.], 
                                                [4., 12.]])
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    assert _tensor_equal(mat_for_iter___d_d, [  [5.-5.2,    1.,], 
                                                [4.,        12.-13.3333]])
    assert _tensor_equal(mat_for_iter___d_d, [  [-0.2,  1.,], 
                                                [4.,    -1.3333]])
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(inverse_of_a___d_EXPANDd, [[-0.1923, -0.1923,], 
                                                    [-0.075,  -0.075]])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd
    assert _tensor_equal(mat_for_iter___d_d, [  [-0.2*-0.1923,  1.*-0.1923,], 
                                                [4.*-0.075,    -1.3333*-0.075]])
    assert _tensor_equal(mat_for_iter___d_d, [  [0.0385,   -0.1923], 
                                                [-0.3,      0.1]])# 和最早的一堆adaptive的方法结果一致。。
    
    y_over_a___d = y_vec___d * inverse_of_a___d
    assert _tensor_equal(y_vec___d, [13., 44.])
    assert _tensor_equal(inverse_of_a___d,  [-0.1923, -0.075])
    assert _tensor_equal(y_over_a___d, [13.*-0.1923, 44*-0.075])    
    assert _tensor_equal(y_over_a___d, [-2.5,       -3.3])    
    assert _tensor_equal(y_over_a___d, [-0.3125*8,  -0.4125*8])#和不adaptive的一致    
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd


    x_vec = torch.zeros(size=[dim])
    print(x_vec)
    for _ii in range(15):
        x_vec= mat_for_iter___d_d@x_vec - y_over_a___d
        
        x_side_error = calc_abs_error(x_vec, base=answer_vec___d)
        y_side_error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
        print(x_vec, x_side_error, y_side_error)
        pass
    assert _tensor_equal(x_vec, answer_vec___d)

    pass#/test

if "maybe my method.    answer unknown" and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    A_mat___d_d = torch.tensor([[5., 1.], 
                                [4., 12.]])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = torch.tensor([13., 44.])
    assert _tensor_shape_check(y_vec___d, dim)

    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat___d_d*A_mat___d_d).sum(dim = 1)
    assert _tensor_equal(A_mat___d_d, [ [5., 1.], 
                                        [4., 12.]])
    assert _tensor_equal(_temp__ercixiang___d, [26., 160.])
    assert _tensor_shape_check(_temp__ercixiang___d, dim)
    _temp__yicixiang___d = A_mat___d_d[iota_of_dim, iota_of_dim]
    assert _tensor_equal(_temp__yicixiang___d, [5., 12.])
    assert _tensor_shape_check(_temp__yicixiang___d, dim)
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    assert _tensor_equal(inverse_of_a___d, [-5/26, -12/160])
    assert _tensor_equal(inverse_of_a___d, [-0.1923, -0.075])
    assert _tensor_shape_check(inverse_of_a___d, dim)
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    assert _tensor_equal(the_a___d, [-26/5, -160/12])
    assert _tensor_equal(the_a___d, [-5.2,  -13.3333])
    assert _tensor_equal(inverse_of_a___d*the_a___d, torch.ones(size=[dim]))
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat___d_d.detach().clone()
    assert _tensor_equal(A_mat___d_d, [ [5., 1.], 
                                        [4., 12.]])
    assert _tensor_equal(mat_for_iter___d_d, [  [5., 1.], 
                                                [4., 12.]])
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    assert _tensor_equal(mat_for_iter___d_d, [  [5.-5.2,    1.,], 
                                                [4.,        12.-13.3333]])
    assert _tensor_equal(mat_for_iter___d_d, [  [-0.2,  1.,], 
                                                [4.,    -1.3333]])
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    assert _tensor_equal(inverse_of_a___d_EXPANDd, [[-0.1923, -0.1923,], 
                                                    [-0.075,  -0.075]])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd
    assert _tensor_equal(mat_for_iter___d_d, [  [-0.2*-0.1923,  1.*-0.1923,], 
                                                [4.*-0.075,    -1.3333*-0.075]])
    assert _tensor_equal(mat_for_iter___d_d, [  [0.0385,   -0.1923], 
                                                [-0.3,      0.1]])# 和最早的一堆adaptive的方法结果一致。。
    
    y_over_a___d = y_vec___d * inverse_of_a___d
    assert _tensor_equal(y_vec___d, [13., 44.])
    assert _tensor_equal(inverse_of_a___d,  [-0.1923, -0.075])
    assert _tensor_equal(y_over_a___d, [13.*-0.1923, 44*-0.075])    
    assert _tensor_equal(y_over_a___d, [-2.5,       -3.3])    
    assert _tensor_equal(y_over_a___d, [-0.3125*8,  -0.4125*8])#和不adaptive的一致    
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd


    x_vec = torch.zeros(size=[dim])
    print(x_vec)
    for _ii in range(15):
        x_vec= mat_for_iter___d_d@x_vec - y_over_a___d
        
        _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
        print(x_vec, _error)
        pass
    _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
    assert _error.max().lt(0.0001)

    pass#/test

if "maybe my method.   random test" and __DEBUG_ME__() and False:
    dim = 4
    iota_of_dim = iota(dim)
    A_mat___d_d = torch.randn(size=[dim, dim])
    #  没写重新排序。。 符号有可能也可以自适应  可能多数情况也不一定非要排序。
    y_vec___d = torch.randn(size=[dim])
    assert _tensor_shape_check(y_vec___d, dim)

    #  this part is the real power of my method.
    _temp__ercixiang___d = (A_mat___d_d*A_mat___d_d).sum(dim = 1)
    _temp__yicixiang___d = A_mat___d_d[iota_of_dim, iota_of_dim]
    inverse_of_a___d = -1. *_temp__yicixiang___d/_temp__ercixiang___d
    the_a___d = -1. *_temp__ercixiang___d/_temp__yicixiang___d
    del _temp__ercixiang___d, _temp__yicixiang___d


    mat_for_iter___d_d = A_mat___d_d.detach().clone()
    mat_for_iter___d_d[iota_of_dim, iota_of_dim] += the_a___d
    inverse_of_a___d_EXPANDd = inverse_of_a___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    mat_for_iter___d_d *= inverse_of_a___d_EXPANDd
    
    y_over_a___d = y_vec___d * inverse_of_a___d
    del the_a___d, inverse_of_a___d, inverse_of_a___d_EXPANDd


    x_vec = torch.zeros(size=[dim])
    for ii in range(115):
        x_vec= mat_for_iter___d_d@x_vec - y_over_a___d

        if ii < 5 or ii % 16 == 1: 
            _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
            print(x_vec, _error)
            pass
        pass
    _error = calc_abs_error(A_mat___d_d@x_vec, base=y_vec___d)
    print(A_mat___d_d)
    print(mat_for_iter___d_d)
    print(_error)
    assert _error.max().lt(0.0001)

    pass#/test










'''太麻烦了，想到了再说吧。'''
'''矩阵优势化'''
if "prototype" and __DEBUG_ME__() and False:
    dim = 4
    iota_of_dim = iota(dim)
    mat_input___d_d = torch.tensor([
        [0.,   1.,   10.,   2.],
        [0.,   10.,  1.,   2.],
        [0.,   10.,  1.,   3.],
        [10.,  1.,   2.,   0.],])
    vec_input___d = torch.tensor([1., 2,3,4])
    flag_still_needs_something = torch.ones(size=[dim]).to(torch.bool)
    assert flag_still_needs_something.all()
    index_still_needs_something = iota_of_dim[flag_still_needs_something]
    assert _tensor_equal(index_still_needs_something, [])
    
    the_arg_max = mat_input___d_d.argmax(dim=1)
    assert False, "1w 太麻烦了，想到了再说吧。"
    pass








if "prototype          adapt the sign of diagonal elements" and __DEBUG_ME__() and False:
    def ____prototype____adapt_the_sign_of_diagonal_elements():
        if "manual value test" and False:
            dim = 3
            iota_of_dim = iota(dim)
            #mat___d_d = torch.randn(size=[dim, dim])
            mat___d_d = torch.tensor([
                [1.,  2.,  3.],
                [1., -2.,  3.],
                [1.,  2., -3.],
                ])
            y_vec___d = torch.tensor([1.,  2.,  3.])

            flag__diag_sign___d = mat___d_d[iota_of_dim, iota_of_dim].gt(0.)
            assert _bool_equal___0_as_false(flag__diag_sign___d, [1, 0,0])
            flag__diag_sign___d_EXPANDd = flag__diag_sign___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
            assert _bool_equal___0_as_false(flag__diag_sign___d_EXPANDd, [  [1,1,1],
                                                                            [0,0,0],
                                                                            [0,0,0],])
            mul_this_to_correct_sign___d_d = flag__diag_sign___d_EXPANDd.to(torch.float32)*2.-1.
            assert _either_1_or_neg1(mul_this_to_correct_sign___d_d)# debug only
            result_mat___d_d = mat___d_d*mul_this_to_correct_sign___d_d
            assert _tensor_equal(result_mat___d_d, [   [ 1.,  2.,  3.],
                                                [-1.,  2., -3.],
                                                [-1., -2.,  3.],])

            mul_this_to_correct_sign___d = flag__diag_sign___d.to(torch.float32)*2.-1.
            assert _either_1_or_neg1(mul_this_to_correct_sign___d)# debug only
            result_y_vec___d = y_vec___d*mul_this_to_correct_sign___d
            assert _tensor_equal(result_y_vec___d, [1., -2., -3.])
            #  assert
            assert result_mat___d_d[iota_of_dim, iota_of_dim].ge(0.).all()
            assert (       mat___d_d[iota_of_dim, iota_of_dim]*       y_vec___d).eq( \
                    result_mat___d_d[iota_of_dim, iota_of_dim]*result_y_vec___d).all()
            assert (       mat___d_d[:, 0]*       y_vec___d).eq( \
                    result_mat___d_d[:, 0]*result_y_vec___d).all()
            assert (       mat___d_d[:, 1]*       y_vec___d).eq( \
                    result_mat___d_d[:, 1]*result_y_vec___d).all()
            pass#/test

        if "random test" and False:
            for dim in [2, 3, 5, 11]:
                iota_of_dim = iota(dim)
                for _ii in range(22):
                    mat___d_d = torch.randn(size=[dim, dim])
                    y_vec___d = torch.randn(size=[dim])

                    flag__diag_sign___d = mat___d_d[iota_of_dim, iota_of_dim].gt(0.)
                    flag__diag_sign___d_EXPANDd = flag__diag_sign___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
                    mul_this_to_correct_sign___d_d = flag__diag_sign___d_EXPANDd.to(torch.float32)*2.-1.
                    assert _either_1_or_neg1(mul_this_to_correct_sign___d_d)# debug only
                    result_mat___d_d = mat___d_d*mul_this_to_correct_sign___d_d

                    mul_this_to_correct_sign___d = flag__diag_sign___d.to(torch.float32)*2.-1.
                    assert _either_1_or_neg1(mul_this_to_correct_sign___d)# debug only
                    result_y_vec___d = y_vec___d*mul_this_to_correct_sign___d
                    #  assert
                    assert result_mat___d_d[iota_of_dim, iota_of_dim].ge(0.).all()
                    assert (       mat___d_d[iota_of_dim, iota_of_dim]*       y_vec___d).eq( \
                            result_mat___d_d[iota_of_dim, iota_of_dim]*result_y_vec___d).all()
                    assert (       mat___d_d[:, 0]*       y_vec___d).eq( \
                            result_mat___d_d[:, 0]*result_y_vec___d).all()
                    assert (       mat___d_d[:, 1]*       y_vec___d).eq( \
                            result_mat___d_d[:, 1]*result_y_vec___d).all()
                    pass#for _ii
                pass#for dim
            pass#/test

        if "simplified" and False and False:
            mat___d_d = torch.randn(size=[dim, dim])
            y_vec___d = torch.randn(size=[dim])
            # safety on shape.
            iota_of_dim = iota(y_vec___d.shape[0])

            flag__diag_sign___d = mat___d_d[iota_of_dim, iota_of_dim].gt(0.)
            flag__diag_sign___d_EXPANDd = flag__diag_sign___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
            mul_this_to_correct_sign___d_d = flag__diag_sign___d_EXPANDd.to(torch.float32)*2.-1.
            assert _either_1_or_neg1(mul_this_to_correct_sign___d_d)# debug only
            result_mat___d_d = mat___d_d*mul_this_to_correct_sign___d_d

            mul_this_to_correct_sign___d = flag__diag_sign___d.to(torch.float32)*2.-1.
            assert _either_1_or_neg1(mul_this_to_correct_sign___d)# debug only
            result_y_vec___d = y_vec___d*mul_this_to_correct_sign___d
            #return result_mat___d_d, result_y_vec___d
            pass#/test

    ____prototype____adapt_the_sign_of_diagonal_elements()
    pass

def adapt_the_sign_of_diagonal_elements(mat___d_d:torch.Tensor, y_vec___d:torch.Tensor) \
            -> tuple[torch.Tensor, torch.Tensor]:
    '''return result_mat___d_d, result_y_vec___d'''
    # safety on shape.
    assert mat___d_d.shape.__len__() == 2
    assert y_vec___d.shape.__len__() == 1
    assert mat___d_d.shape[0] == mat___d_d.shape[1]
    assert mat___d_d.shape[0] == y_vec___d.shape[0]

    dim = y_vec___d.shape[0]
    iota_of_dim = iota(dim)

    flag__diag_sign___d = mat___d_d[iota_of_dim, iota_of_dim].gt(0.)
    flag__diag_sign___d_EXPANDd = flag__diag_sign___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    mul_this_to_correct_sign___d_d = flag__diag_sign___d_EXPANDd.to(torch.float32)*2.-1.
    assert _either_1_or_neg1(mul_this_to_correct_sign___d_d)# debug only
    result_mat___d_d = mat___d_d*mul_this_to_correct_sign___d_d

    mul_this_to_correct_sign___d = flag__diag_sign___d.to(torch.float32)*2.-1.
    assert _either_1_or_neg1(mul_this_to_correct_sign___d)# debug only
    result_y_vec___d = y_vec___d*mul_this_to_correct_sign___d

    return result_mat___d_d, result_y_vec___d
if "func ver test" and __DEBUG_ME__() and False:
    def ____test____adapt_the_sign_of_diagonal_elements():
        if "equivalance" and True:
            for dim in [2, 3, 5, 11]:
                iota_of_dim = iota(dim)
                for _ii in range(22):
                    mat___d_d = torch.randn(size=[dim, dim])
                    y_vec___d = torch.randn(size=[dim])

                    flag__diag_sign___d = mat___d_d[iota_of_dim, iota_of_dim].gt(0.)
                    flag__diag_sign___d_EXPANDd = flag__diag_sign___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
                    mul_this_to_correct_sign___d_d = flag__diag_sign___d_EXPANDd.to(torch.float32)*2.-1.
                    assert _either_1_or_neg1(mul_this_to_correct_sign___d_d)# debug only
                    result_mat___d_d = mat___d_d*mul_this_to_correct_sign___d_d

                    mul_this_to_correct_sign___d = flag__diag_sign___d.to(torch.float32)*2.-1.
                    assert _either_1_or_neg1(mul_this_to_correct_sign___d)# debug only
                    result_y_vec___d = y_vec___d*mul_this_to_correct_sign___d
                    #  assert
                    assert result_mat___d_d[iota_of_dim, iota_of_dim].ge(0.).all()
                    assert (       mat___d_d[iota_of_dim, iota_of_dim]*       y_vec___d).eq( \
                            result_mat___d_d[iota_of_dim, iota_of_dim]*result_y_vec___d).all()
                    assert (       mat___d_d[:, 0]*       y_vec___d).eq( \
                            result_mat___d_d[:, 0]*result_y_vec___d).all()
                    assert (       mat___d_d[:, 1]*       y_vec___d).eq( \
                            result_mat___d_d[:, 1]*result_y_vec___d).all()

                    #  func ver
                    #  func ver
                    func_ver__result_mat___d_d, func_ver__result_y_vec___d = \
                            adapt_the_sign_of_diagonal_elements(mat___d_d=mat___d_d, y_vec___d=y_vec___d)
                    assert _tensor_equal(result_mat___d_d, func_ver__result_mat___d_d)
                    assert _tensor_equal(result_y_vec___d, func_ver__result_y_vec___d)
                    pass#for _ii
                pass#for dim
            pass#/test
        return
    ____test____adapt_the_sign_of_diagonal_elements()
    pass





    
    





    # mat___d_d[iota_of_dim, iota_of_dim] *= 0.1


    # ercifang = mat___d_d@mat___d_d
    # sancifang = ercifang@mat___d_d
    # sicifang = ercifang@ercifang





'''应该是没有这个说法的。
一个主对角元是0，或者非常接近0的方阵，的2次方，4次方，都是主对角元占优的方阵'''
if "emmm???" and __DEBUG_ME__() and True:
    dim = 3
    iota_of_dim = iota(dim)
    mat___d_d = torch.randn(size=[dim, dim])
    dummy_y_vec = torch.randn(size=[dim])
    mat___d_d, _ = adapt_the_sign_of_diagonal_elements(mat___d_d, dummy_y_vec)
    del dummy_y_vec
    mat___d_d[iota_of_dim, iota_of_dim] *= 0.1  #  非常的不优势。  这一句加不加都一样.

    aa2 = mat___d_d@mat___d_d
    aa3 = aa2@mat___d_d
    aa4 = aa3@mat___d_d

    aa8 = aa4@aa4
    aa16 = aa8@aa8
    print(aa2)
    print(aa3)
    print(aa4)
    print()
    print(aa8)
    print(aa16)
    pass







1w
最后一个可能有点说法的就是，动力学。
现在的初步思路是，x1-x0是一个向量，x2-x1也是向量。
他们的比值和x0-x, x1-x的比值一样，因为相似三角形。
这个比值越悬殊，越好。

再说吧。不想深入了。



或者写一个2d的情况可视化一下。看看在移项的时候，改变移的值，和拿两个结果来线性插值，到底是不是相同的结果。




甚至是不是可以用神经网络求一个近似的A逆(inverse)，记为G
GAx == Gy
左边GA合并，右边合并，最后形式和Ax == y是一样的。
这个GA合并之后大概就是对角比较优的了。

其实对角占优的几何意义很可能就是没有太多的旋转，主要是缩放，也就是迭代过程在高维空间里面基本是跑直线。




