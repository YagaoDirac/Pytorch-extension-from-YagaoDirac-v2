from typing import Literal
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from pytorch_yagaodirac_v2.Util import accumulative_mul, _bool_equal___0_as_false, all_False, \
        _tensor_equal, _tensor_shape_check, iota, is_list_int, _float_equal, \
        get_vector_length, \
        round_to_power_of_2, \
        _either_1_or_neg1
        

from pytorch_yagaodirac_v2.Random import rand_sign, random_standard_vector, random_rotation_matrix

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







'''This file is the 2nd part of   Solving the system of linear equations.py'''

'''先确认一下可视化工具'''









'''copied from   Solving the system of linear equations.py'''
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










from matplotlib import pyplot as plt

'''copied from   Solving the system of linear equations.py
Then, added some visualization.'''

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
        plt.scatter(x_vec[0], x_vec[1])
        x_side_error = calc_abs_error(x_vec, base=answer_vec)
        y_side_error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, x_side_error, y_side_error)
        pass
    plt.show()

    pass#/test

if "a bit wrong" and __DEBUG_ME__() and False and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec = torch.tensor([2., 3.])
    A_mat = torch.tensor([  [1., 2.], 
                            [-1., 4.]])
    y_vec = A_mat@answer_vec
    assert _tensor_shape_check(y_vec, dim)
    # assert _tensor_equal(y_vec, [19., 28.])


    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    # assert _tensor_equal(B_mat, [   [0.,  -5.], 
    #                                 [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    #assert _tensor_equal(diagonal_element_of_A___d, [2., 8.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    #assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    # assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
    #                                                                     [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    # assert _tensor_equal(B_mat, [   [0.,        -0.2], 
    #                                 [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    # assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    x_vec = torch.zeros_like(answer_vec)
    print(x_vec)
    print(B_mat)


    assert False, '''no, this idea is wrong.'''
    # stored_scale_factor_of_x___d = get_vector_length(B_mat.T)
    # _temp__stored_scale_factor_of_x___EXPANDd_d = stored_scale_factor_of_x___d.reshape(shape=[1, dim]).expand(size=[dim, dim])

    # B_mat_in_iter = B_mat/_temp__stored_scale_factor_of_x___EXPANDd_d
    # #del _temp__stored_scale_factor_of_x___EXPANDd_d
    # aaa = get_vector_length(B_mat_in_iter.T)



    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter
        plt.scatter(x_vec[0], x_vec[1])
        x_side_error = calc_abs_error(x_vec, base=answer_vec)
        y_side_error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, x_side_error, y_side_error)
        pass
    plt.show()

    pass#/test










'''先用中文写一遍。
这个测试看到了2种模式，一种是循环的，一种是发散的。
先说循环的。就是单位圆在旋转和缩放的反复交替作用下，在一个周期之后会回到类似单位圆的状态。
当然这个地方就包含了面积不变。这个是通过缩放方阵的所有缩放，乘积等于1，也就是虽然不同方向缩放
不一样，但是是保持面积不变的。
实际观察到的情况是，当椭圆的长轴跨越45度角度的时候，就会开始变回单位圆。
也就是说，这个2维平面被分成了4个区域，或者说靠近x轴的2个区域，和靠近y轴的。
如果靠近x轴的是发散区，那么圆会逐渐的变成一个左右方向长的椭圆。
因为缩放方阵里面只有2个数，一个的绝对值大于1，另外一个的绝对值肯定小于1，所以肯定是收缩区。
同时还有一个效应是，缩放会把这个椭圆往发散区的坐标轴方向旋转，但是是以椭圆的长短轴的视角来考虑。
第二种模式就是发散。
如果这个缩放附带的旋转，比旋转强，那么椭圆的长轴就永远不会跑到收缩区，最终会在一个接近45度的地方一直变长。
我虽然没测，但是我的直觉告诉我，如果以一个45度旋转的椭圆为起点，先缩放，让长轴进入发散区，
再旋转，如果长轴依然在发散区，那么长轴应该就不存在进入收缩区并持续收缩的可能了。

但是这个行为可能只在2维里面能观察到，理由是，旋转本身是一个两个维度交换摆幅的行为，
旋转能抑制的缩放，除了量之外，还有一个方向的限制。
如果是3维或者更高维，不在旋转的方向上的维度的缩放会在不受任何影响的情况下积累。
即将做这个测试。

ok，let me google translate this.
This test reveals two distinct patterns: one cyclical and the other divergent.
Let’s start with the cyclical pattern. Under the alternating, repetitive influence of rotation and scaling, a unit circle eventually returns to a state resembling its original form after one complete cycle.
Implicit in this is the preservation of area: the product of all scaling factors in the transformation matrix equals 1. This means that even though scaling varies across different directions, the total area remains constant.
Empirical observation shows that when the major axis of the ellipse crosses the 45-degree mark, it begins to revert toward a unit circle.
In other words, the 2D plane is effectively divided into four regions—specifically, those oriented toward the x-axis and those toward the y-axis.
If the region near the x-axis acts as a "divergent" zone, the circle will gradually elongate into an ellipse stretched along the horizontal axis.
Since the scaling matrix contains only two values—one with an absolute value greater than 1 and the other less than 1—there is necessarily a corresponding "contractive" zone.
Furthermore, the scaling process tends to rotate the ellipse toward the axes of the divergent zone, when viewed from the perspective of the ellipse’s major and minor axes.
The second pattern is divergence.
If the rotation associated with the transformation is sufficiently strong, the major axis of the ellipse may never enter the contractive zone; instead, it will continue to elongate indefinitely while remaining near the 45-degree orientation.
Although I haven’t tested this yet, my intuition suggests that if we begin with an ellipse rotated at 45 degrees and apply scaling that pushes the major axis into the divergent zone, subsequent rotations—provided they don't shift the major axis out of that zone—will prevent it from ever entering the contractive zone, where it would otherwise shrink.
However, this behavior may be unique to two dimensions. This is because rotation essentially involves an exchange of magnitudes between two dimensions; its ability to counteract scaling is constrained not just by the *magnitude* of the scaling, but also by its *direction*.
In three or more dimensions, scaling along axes not involved in the rotation can accumulate without any counteracting effect.
I am about to conduct this test.

'''
if "VISUAL   what is prod of diag_mat and rotation_mat and then repeat.    赛博揉面     2d" \
                                                                        and __DEBUG_ME__() and False:
    dim = 2 # can only be 2
    iota_of_dim = iota(dim)

    #  diag_mat
    '''I tried to make the vector length of the diagonal elements to 1. But this is wrong.
    # _temp__the_diag_elements___d = torch.randn(size=[dim])
    # _temp__the_diag_elements___d = _temp__the_diag_elements___d/ get_vector_length(_temp__the_diag_elements___d)
    # assert _tensor_shape_check(_temp__the_diag_elements___d, dim)
    # assert _tensor_equal(get_vector_length(_temp__the_diag_elements___d), [1.])
    # diag_mat = torch.zeros(size=[dim, dim])
    # diag_mat[iota_of_dim, iota_of_dim] = _temp__the_diag_elements___d
    # del _temp__the_diag_elements___d
    # assert diag_mat.ne(0.).to(torch.int32).sum() == dim# maybe unstable.
    # assert diag_mat[iota_of_dim, iota_of_dim].ne(0.).to(torch.int32).sum() == dim# maybe unstable.
    '''
    '''I guess it should be prod of abs of diagonal elements should be 1'''
    _temp__first_element = random.random()*5.+0.3
    # if random.random()<0.5:
    #     _temp__first_element*=-1.
    #     pass
    _temp__second_element = 1./_temp__first_element
    # if random.random()<0.5:
    #     _temp__second_element*=-1.
    #     pass
    diag_mat = torch.tensor([   [_temp__first_element,  0.], 
                                [0., _temp__second_element]])

    #  rotation_mat
    rotation_mat = random_rotation_matrix(dim=dim)
    assert _tensor_equal(get_vector_length(rotation_mat), torch.ones(size=[dim]))
    assert _tensor_equal(get_vector_length(rotation_mat.T), torch.ones(size=[dim]))
    #  points
    _temp__zero_to_2_pi = torch.linspace(start=0., end= torch.pi*2, steps=24)
    points = torch.empty(size=(2, 24))
    points.fill_(torch.nan)
    points[0] = _temp__zero_to_2_pi.sin()
    points[1] = _temp__zero_to_2_pi.cos()
    assert all_False(points.isnan())
    del _temp__zero_to_2_pi
    plt.scatter(points[0], points[1])
    plt.scatter(points[0, 0], points[1, 0])
    plt.scatter(points[0, 1:3], points[1, 1:3])
    plt.plot([rotation_mat[0, 0].item(), rotation_mat[0, 0].item()], [0, rotation_mat[0, 1].item()])
    plt.plot([0, _temp__first_element], [0, 0])
    plt.plot([0, 0], [0, _temp__second_element])
    plt.plot([-1, -1, 1, 1, -1], [-1, 1, 1, -1, -1])
    plt.show()

    print(diag_mat)
    print(diag_mat[iota_of_dim, iota_of_dim])
    print(rotation_mat)
    print(f"comb d@r {diag_mat@rotation_mat}")
    print(f"comb r@d {rotation_mat@diag_mat}")
    accumulation_mat = torch.eye(n=dim)
    for _ii in range(1111):
        points = diag_mat@rotation_mat@points  #  into a narrow stride
        #points = rotation_mat@diag_mat@points  #  into a narrow stride
        #points = rotation_mat@points  #  only rotates
        #points = diag_mat@points  #  emmm new version looks correct.
        accumulation_mat = diag_mat@rotation_mat@accumulation_mat
        svd_obj_of_accumulation_mat = accumulation_mat.svd()
        the_s_vec_inside_svd = svd_obj_of_accumulation_mat.S
        assert _tensor_shape_check(the_s_vec_inside_svd, dim)
        the_accumulative_product_of_s = 1.
        for ii_dim_in_s in range(the_s_vec_inside_svd.nelement()):
            the_accumulative_product_of_s *= the_s_vec_inside_svd[ii_dim_in_s].item()
            pass

        print(f"svd of accumulation {the_s_vec_inside_svd}, abs of prod is {abs(the_accumulative_product_of_s)}")

        plt.scatter(points[0], points[1])
        plt.scatter(points[0, 0], points[1, 0])
        plt.scatter(points[0, 1:3], points[1, 1:3])
        plt.plot([rotation_mat[0, 0].item(), rotation_mat[0, 0].item()], [0, rotation_mat[0, 1].item()])
        plt.plot([0, _temp__first_element], [0, 0])
        plt.plot([0, 0], [0, _temp__second_element])
        plt.plot([-1, -1, 1, 1, -1], [-1, 1, 1, -1, -1])
        plt.show()
        pass
    pass#/test
#1w继续。看看更高维是不是也是赛博揉面。
#1w继续。看看更高维是不是也是赛博揉面。
#1w继续。看看更高维是不是也是赛博揉面。
#1w继续。看看更高维是不是也是赛博揉面。







if "VISUAL   what is prod of diag_mat and rotation_mat and then repeat.    赛博揉面     3d" \
                                                                        and __DEBUG_ME__() and True:
    print("the 3d ver")
    dim = 3 # can only be 3
    iota_of_dim = iota(dim)

    #  diag_mat
    '''I guess it should be prod of abs of diagonal elements should be 1'''
    _temp___diag_elements = torch.rand(size=[dim])*2.+0.2
    _temp___diag_elements[-1] = 1.
    _temp___diag_elements[-1] /= _temp___diag_elements[0]
    _temp___diag_elements[-1] /= _temp___diag_elements[1]
    assert _tensor_equal(accumulative_mul(_temp___diag_elements.reshape([1, dim])), [1.])

    diag_mat = torch.zeros(size=[dim, dim])
    diag_mat[iota_of_dim, iota_of_dim] = _temp___diag_elements
    assert _tensor_equal(accumulative_mul(diag_mat[iota_of_dim, iota_of_dim].reshape([1, dim])), [1.])
    assert diag_mat[iota_of_dim, iota_of_dim].ne(0.).to(torch.int32).sum() == dim       # maybe unstable
    assert diag_mat.ne(0.).to(torch.int32).sum() == dim       # maybe unstable
    del _temp___diag_elements

    #  rotation_mat
    rotation_mat = random_rotation_matrix(dim=dim)
    assert _tensor_equal(get_vector_length(rotation_mat), torch.ones(size=[dim]))
    assert _tensor_equal(get_vector_length(rotation_mat.T), torch.ones(size=[dim]))
    #  points
    _temp__zero_to_2_pi = torch.linspace(start=0., end= torch.pi*2, steps=24)
    points = torch.empty(size=(3, 24))
    points.fill_(torch.nan)
    points[0] = _temp__zero_to_2_pi.sin()
    points[1] = _temp__zero_to_2_pi.cos()
    points[2].fill_(0.)
    #  要不要旋转一下？？？
    #  要不要旋转一下？？？
    #  要不要旋转一下？？？
    assert all_False(points.isnan())
    del _temp__zero_to_2_pi
    plt.scatter(points[0], points[1])
    plt.scatter(points[0, 0], points[1, 0])
    plt.scatter(points[0, 1:3], points[1, 1:3])
    plt.plot([rotation_mat[0, 0].item(), rotation_mat[0, 0].item()], [0, rotation_mat[0, 1].item()])
    # plt.plot([0, _temp__first_element], [0, 0])
    # plt.plot([0, 0], [0, _temp__second_element])
    plt.plot([-1, -1, 1, 1, -1], [-1, 1, 1, -1, -1])
    plt.show()

    print(diag_mat)
    print(diag_mat[iota_of_dim, iota_of_dim])
    print(rotation_mat)
    print(f"comb d@r {diag_mat@rotation_mat}")
    print(f"comb r@d {rotation_mat@diag_mat}")
    accumulation_mat = torch.eye(n=dim)
    for _ii in range(1111):
        points = diag_mat@rotation_mat@points  #  into a narrow stride
        #points = rotation_mat@diag_mat@points  #  into a narrow stride
        #points = rotation_mat@points  #  only rotates
        #points = diag_mat@points  #  emmm new version looks correct.
        accumulation_mat = diag_mat@rotation_mat@accumulation_mat
        svd_obj_of_accumulation_mat = accumulation_mat.svd()
        the_s_vec_inside_svd = svd_obj_of_accumulation_mat.S
        assert _tensor_shape_check(the_s_vec_inside_svd, dim)
        the_accumulative_product_of_s = 1.
        for ii_dim_in_s in range(the_s_vec_inside_svd.nelement()):
            the_accumulative_product_of_s *= the_s_vec_inside_svd[ii_dim_in_s].item()
            pass

        print(f"svd of accumulation {the_s_vec_inside_svd}, abs of prod is {abs(the_accumulative_product_of_s)}")

        plt.scatter(points[0], points[1])
        plt.scatter(points[0, 0], points[1, 0])
        plt.scatter(points[0, 1:3], points[1, 1:3])
        plt.plot([rotation_mat[0, 0].item(), rotation_mat[0, 0].item()], [0, rotation_mat[0, 1].item()])
        # plt.plot([0, _temp__first_element], [0, 0])
        # plt.plot([0, 0], [0, _temp__second_element])
        plt.plot([-1, -1, 1, 1, -1], [-1, 1, 1, -1, -1])
        plt.show()
        pass
    pass#/test
#1w



1w继续？？？
1w继续？？？
1w继续？？？
1w继续？？？
1w继续？？？























if "xxxxxxxxxx       忘了这个是要干嘛了。。。  " and __DEBUG_ME__() and False:
    dim = 2
    iota_of_dim = iota(dim)
    answer_vec = torch.tensor([2., 3.])
    A_mat = torch.tensor([  [1., 2.], 
                            [-2., 1.]])
    y_vec = A_mat@answer_vec
    assert _tensor_shape_check(y_vec, dim)
    # assert _tensor_equal(y_vec, [19., 28.])


    B_mat = A_mat.detach().clone()
    B_mat[iota_of_dim, iota_of_dim] = 0.
    B_mat *= -1.
    # assert _tensor_equal(B_mat, [   [0.,  -5.], 
    #                                 [-2.,  0.]])

    diagonal_element_of_A___d = A_mat[iota_of_dim, iota_of_dim]
    #assert _tensor_equal(diagonal_element_of_A___d, [2., 8.])
    reversed_diagonal_element_of_A___d = 1./diagonal_element_of_A___d
    #assert _tensor_equal(reversed_diagonal_element_of_A___d, [0.2, 0.1666])
    reversed_diagonal_element_of_A___d_EXPANDd = reversed_diagonal_element_of_A___d.reshape(shape=[dim, 1]).expand(size=[dim, dim])
    # assert _tensor_equal(reversed_diagonal_element_of_A___d_EXPANDd, [  [0.2,     0.2], 
    #                                                                     [0.1666, 0.1666]])
    B_mat = B_mat*reversed_diagonal_element_of_A___d_EXPANDd
    # assert _tensor_equal(B_mat, [   [0.,        -0.2], 
    #                                 [-0.3333,  0.]])
    y_in_iter = y_vec*reversed_diagonal_element_of_A___d
    # assert  _tensor_equal(y_in_iter, [2.6, 3.6666])

    del diagonal_element_of_A___d, reversed_diagonal_element_of_A___d, reversed_diagonal_element_of_A___d_EXPANDd

    x_vec = torch.zeros_like(answer_vec)
    print(x_vec)
    print(B_mat)





    for _ii in range(15):
        x_vec = B_mat@x_vec + y_in_iter
        plt.scatter(x_vec[0], x_vec[1])
        x_side_error = calc_abs_error(x_vec, base=answer_vec)
        y_side_error = calc_abs_error(A_mat@x_vec, base=y_vec)
        print(x_vec, x_side_error, y_side_error)
        pass
    plt.show()

    pass#/test




