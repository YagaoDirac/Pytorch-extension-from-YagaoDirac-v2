import time
from typing import List, Tuple, Optional, Literal
import torch
import math, random
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
#from pytorch_yagaodirac_v2.timeit_yagaodirac import timeit
from pytorch_yagaodirac_v2.Util import all_False, _tensor_equal, _tensor_shape_check

def __DEBUG_ME__()->bool:
    return __name__ == "__main__"


import sys
def _line_():
    caller_s_frame = sys._getframe(1)
    caller_s_line_number = caller_s_frame.f_lineno
    assert caller_s_line_number is not None
    return caller_s_line_number#######










if "prototype" and __DEBUG_ME__() and False:
    def ____prototype____draw_circle____():
        from matplotlib import pyplot as plt
        SEGMENT = 121

        radius = 2.
        center_x = 3.
        center_y = 4.

        circle___2_dots = torch.empty(size=[2, SEGMENT])
        circle___2_dots.fill_(torch.nan)
        _temp__angle = torch.linspace(start=0, end = torch.pi*2, steps=SEGMENT)
        circle___2_dots[0] = _temp__angle.sin()*radius+center_x
        circle___2_dots[1] = _temp__angle.cos()*radius+center_y
        assert all_False(circle___2_dots.isnan())
        del _temp__angle

        plt.plot(circle___2_dots[0], circle___2_dots[1])
        plt.show()

        return
    ____prototype____draw_circle____()
    pass

def before_plot_circle(radius = 1., center_x = 0., center_y = 0., SEGMENT = 121)->torch.Tensor:
    '''
    circle___2_dots = before_plot_circle( fill in the parameters )
    plt.plot(circle___2_dots[0], circle___2_dots[1])
    plt.show()
    '''
    assert radius>0.
    assert SEGMENT>8
    from matplotlib import pyplot as plt

    circle___2_dots = torch.empty(size=[2, SEGMENT])
    circle___2_dots.fill_(torch.nan)
    _temp__angle = torch.linspace(start=0, end = torch.pi*2, steps=SEGMENT)
    circle___2_dots[0] = _temp__angle.sin()*radius+center_x
    circle___2_dots[1] = _temp__angle.cos()*radius+center_y
    assert all_False(circle___2_dots.isnan())
    del _temp__angle
    return circle___2_dots
if "test" and __DEBUG_ME__() and False:
    def ____test____before_plot_circle():
        if "equavalence" and False:
            SEGMENT = 121
            
            radius = 2.
            center_x = 3.
            center_y = 4.
    
            circle___2_dots = torch.empty(size=[2, SEGMENT])
            circle___2_dots.fill_(torch.nan)
            _temp__angle = torch.linspace(start=0, end = torch.pi*2, steps=SEGMENT)
            circle___2_dots[0] = _temp__angle.sin()*radius+center_x
            circle___2_dots[1] = _temp__angle.cos()*radius+center_y
            assert all_False(circle___2_dots.isnan())
            del _temp__angle
            #  func ver
            #  func ver
            func_ver___circle___2_dots = before_plot_circle(radius=radius, center_x = center_x,center_y = center_y,SEGMENT = SEGMENT)
            assert _tensor_equal(circle___2_dots, func_ver___circle___2_dots)
            pass#/test

        if "random test" and False:
            
            for SEGMENT in [37,53,75]:
                for radius in [0.1, 0.6, 1.5]:
                    for center_x in [-0.5, 0., 1.6]:
                        for center_y in [-1.5, 0., 3.6]:
                            for _ii in range(6):
                        
                                circle___2_dots = torch.empty(size=[2, SEGMENT])
                                circle___2_dots.fill_(torch.nan)
                                _temp__angle = torch.linspace(start=0, end = torch.pi*2, steps=SEGMENT)
                                circle___2_dots[0] = _temp__angle.sin()*radius+center_x
                                circle___2_dots[1] = _temp__angle.cos()*radius+center_y
                                assert all_False(circle___2_dots.isnan())
                                del _temp__angle
                                #  func ver
                                #  func ver
                                func_ver___circle___2_dots = before_plot_circle(radius=radius, center_x = center_x,center_y = center_y,SEGMENT = SEGMENT)
                                assert _tensor_equal(circle___2_dots, func_ver___circle___2_dots)
                                pass#for _ii
                            pass#for center_y
                        pass#for center_x
                    pass#for radius
                pass#for SEGMENT
            pass#/test

        return
    ____test____before_plot_circle()
    pass









def find_the_third_vertex_of_triangle(cos_ACB:float, ratio_AC_over_BC:float)->tuple[float, float]:#torch.Tensor:
    '''
    return result_x, result_y

    point A is 0, 0 \n
    point B is 1, 0 \n
    giving cosine of angle ACB, and ratio AC/BC, calc the 3nd vertex of the triangle.

    Angle in deg, not in rad.


    Formation is [x, y]
    return is the center of the circle. y is always >= 0
    '''
    assert cos_ACB>-1. and cos_ACB<1.
    assert ratio_AC_over_BC>0.

    ratio_AB_over_BC = math.sqrt(ratio_AC_over_BC*ratio_AC_over_BC+1-2*ratio_AC_over_BC*1*cos_ACB)
    len_BC = 1./ratio_AB_over_BC
    len_AC = ratio_AC_over_BC*len_BC

    cos_of__angle_CAB = (1 - ratio_AC_over_BC*ratio_AC_over_BC - ratio_AB_over_BC*ratio_AB_over_BC)/(2*ratio_AB_over_BC*ratio_AC_over_BC)
    sin_of__angle_CAB = math.sqrt(1 - cos_of__angle_CAB*cos_of__angle_CAB)

    result_x = cos_of__angle_CAB*-1.
    result_y = sin_of__angle_CAB

    return result_x, result_y
if "test" and __DEBUG_ME__() and True:
    def ____test____find_the_third_vertex_of_triangle():
        result_x, result_y = find_the_third_vertex_of_triangle(math.cos(math.pi/4), math.sqrt(0.5))
        assert _tensor_equal([result_x, result_y], [0., 1.])
        result_x, result_y = find_the_third_vertex_of_triangle(math.cos(math.pi/4), math.sqrt(2.))
        assert _tensor_equal([result_x, result_y], [1., 1.])
        1w
        1w
        1w
        1w
        1w这个地方不对。

        暂时不是很想继续了。我留个笔记吧。
        就是在迭代式的解线性方程组的时候，迭代过程是上一步的x向量，乘一个经过变化的系数方阵，再加一个向量。
        如果我增加一个维度，强行做成只有一个乘法的那个结构，根据svd 的理论，相当于旋转，缩放，然后另外一个旋转。
        连续乘的时候，根据我的测试，svd的中间那个对角阵的对角线的累乘的绝对值，作为指标，这个指标也会得到一个迭代次数次方。
        这种情况下，在这个多一维的维度里面，迭代过程中的x向量是否会在一个平面上？假设不考虑特殊情况。
        如果在同一个平面上，那么就可以直接把这个中心用几何的方式求出来。
        于是理论上，线性方程组的复杂度就从3次方变成2次方了。

        then, google translate
        In the iterative solution of a system of linear equations, the iterative process involves taking the $x$ vector from the previous step, multiplying it by a modified square coefficient matrix, and adding a vector.
If I introduce an additional dimension to force the process into a structure consisting solely of a single matrix multiplication, then—based on Singular Value Decomposition (SVD) theory—this is equivalent to a rotation, a scaling, and another rotation.
My tests indicate that when such multiplications are performed repeatedly, the absolute value of the cumulative product of the diagonal elements (from the central diagonal matrix in the SVD) serves as a metric; this metric effectively scales by a factor raised to the power of the iteration count.
In this scenario—assuming no special cases—does the $x$ vector, throughout the iterative process, remain confined to a single plane within this augmented, higher-dimensional space?
If it does indeed lie on a single plane, then the center point could be determined directly through geometric methods.
Consequently, in theory, the computational complexity of solving a system of linear equations could be reduced from cubic to quadratic.



        result_x, result_y = find_the_third_vertex_of_triangle(math.cos(math.pi/2), 1.)
        assert _tensor_equal([result_x, result_y], [0.5, 0.5])


        return
    ____test____find_the_third_vertex_of_triangle()
    pass































# def find_center_of_circle__ver_1(the_third_point:torch.Tensor)->torch.Tensor:
#     '''
#     point 1 is 0, 0 \n
#     point 2 is 1, 0 \n
#     only the 3rd point is needed.
#     Formation is [x, y]
#     return is the center of the circle.
#     '''
#     assert the_third_point.shape.__len__() == 1
#     assert the_third_point.shape[0] == 2
















