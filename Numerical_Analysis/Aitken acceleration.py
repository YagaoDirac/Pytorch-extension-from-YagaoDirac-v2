from typing import Literal
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from pytorch_yagaodirac_v2.Util import accumulative_mul, _bool_equal___0_as_false, all_False, \
        _tensor_equal, _tensor_shape_check, iota, is_list_int, _float_equal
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












'''reference www.bilibili.com/video/BV1eE411y7G9'''






'''Conclusion: basically, Aitken is (?*x*x + ?*x + ?)/(?*x + ?). 2 order over 1 order.
Or, derive it a lil bit, you get ?/(?*x + ?) + ?*x + ?. '''
def Aitken(x0:float|torch.Tensor, x1:float|torch.Tensor, x2:float|torch.Tensor, 
            range_safety_factor:float|None = 5.)->tuple[float|torch.Tensor, bool|None]:
    '''return result, is_good_result

    is_good_result can be True, False, for good/bad, or None, for not checked.
    
    Set range_safety_factor to None to ignore the safety check.
    If you need absolute range check, manually check it.'''

    numerator = x0*x2-x1*x1
    denominator = x0-2.*x1+x2
    result = numerator/denominator

    # no range check.
    if range_safety_factor is None:
        return result, None

    # with range check
    assert range_safety_factor>0.

    # if type(x0) == float:
    #     assert type(x1) == float
    #     assert type(x2) == float
    #     the_max:float|torch.Tensor = max(max(x0,x1),x2)
    #     the_min:float|torch.Tensor = min(min(x0,x1),x2)
    #     pass
    # elif isinstance(x0, torch.Tensor):
    #     assert isinstance(x1, torch.Tensor)
    #     assert isinstance(x2, torch.Tensor)
    #     the_max = x0.maximum(x1).maximum(x2)
    #     the_min = x0.minimum(x1).minimum(x2)
    #     pass
    # else:
    #     assert False, "unknown type. If x0 is int, convert it into float"
    #     pass

    if isinstance(x0, torch.Tensor):
        x0 = x0.item()
        pass
    if isinstance(x1, torch.Tensor):
        x1 = x1.item()
        pass
    if isinstance(x2, torch.Tensor):
        x2 = x2.item()
        pass
    the_max = max(max(x0,x1),x2)
    the_min = min(min(x0,x1),x2)


    ori_range_size = the_max-the_min
    result_range_max = the_max + range_safety_factor*ori_range_size
    result_range_min = the_min - range_safety_factor*ori_range_size

    if type(result) == float:
        result_item = result
        pass
    elif isinstance(result, torch.Tensor):
        result_item = result.item()
        pass
    else:
        assert False, "unreachable, probably some bad type."
        pass

    is_good_result = result_item > result_range_min 
    is_good_result = is_good_result and result_item < result_range_max
    # if isinstance(is_good_result, torch.Tensor):
    #     is_good_result = bool(is_good_result)
    #     assert False, "untested"
    #     pass

    return result, is_good_result
if "test" and __DEBUG_ME__() and False:
    def ____test____Aitken():

        '''conclusion:  Aitken as a function is the same as y == 1/(x+?) +?. Nothing fancy.'''

        if "scan x2 with fixed x0, x1" and False:
            X0 = -2.
            X1 = -1.

            #  part 1, upper left
            x2_list = torch.arange(start=-3., end=-0.15, step=0.01)
            y_axis___part_1 = torch.empty_like(x2_list)
            y_axis___part_1.fill_(torch.nan)
            for ii in range(x2_list.nelement()):
                y_axis___part_1[ii] ,_ = Aitken(x0 = X0, x1 = X1, x2=x2_list[ii], range_safety_factor=None)
                pass
            assert all_False(y_axis___part_1.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x2_list, y_axis___part_1, c = "#ff000066", linestyle = "--")

            #  part 2, lower right
            x2_list = torch.arange(start=0.15, end=3., step=0.01)
            y_axis___part_2 = torch.empty_like(x2_list)
            y_axis___part_2.fill_(torch.nan)
            for ii in range(x2_list.nelement()):
                y_axis___part_2[ii] ,_ = Aitken(x0 = X0, x1 = X1, x2=x2_list[ii], range_safety_factor=None)
                pass
            assert all_False(y_axis___part_2.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x2_list, y_axis___part_2, c = "#ff000066", linestyle = "--")

            plt.plot([-2, 2], [-2, -2], c = "#0004ffff", linewidth = 1)
            plt.plot([ 0, 0], [-6,  2], c = "#0004ffff", linewidth = 1)

            #  ref
            x2_list = torch.arange(start=-3., end=-0.15, step=0.01)
            ref__y_axis___part_1 = -1./(x2_list) -2.
            assert _tensor_equal(y_axis___part_1, ref__y_axis___part_1)
            plt.plot(x2_list, ref__y_axis___part_1, c = "#00ff3c5f", linestyle = '-.')

            x2_list = torch.arange(start=0.15, end=3., step=0.01)
            ref__y_axis___part_2 = -1./(x2_list) -2.
            assert _tensor_equal(y_axis___part_2, ref__y_axis___part_2)
            plt.plot(x2_list, ref__y_axis___part_2, c = "#00ff3c5f", linestyle = '-.')

            plt.show()
            pass#/test


        if "scan x1 with fixed x0, x2         case 1" and False:
            X0 = -1.
            X2 =  1.

            #  part 1, upper left
            x1_list = torch.arange(start=-3., end=-0.15, step=0.01)
            y_axis___part_1 = torch.empty_like(x1_list)
            y_axis___part_1.fill_(torch.nan)
            for ii in range(x1_list.nelement()):
                y_axis___part_1[ii] ,_ = Aitken(x0 = X0, x1=x1_list[ii], x2 = X2, range_safety_factor=None)
                pass
            assert all_False(y_axis___part_1.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x1_list, y_axis___part_1, c = "#ff000066", linestyle = "--")

            #  part 2, lower right
            x1_list = torch.arange(start=0.15, end=3., step=0.01)
            y_axis___part_2 = torch.empty_like(x1_list)
            y_axis___part_2.fill_(torch.nan)
            for ii in range(x1_list.nelement()):
                y_axis___part_2[ii] ,_ = Aitken(x0 = X0, x1=x1_list[ii], x2 = X2, range_safety_factor=None)
                pass
            assert all_False(y_axis___part_2.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x1_list, y_axis___part_2, c = "#ff000066", linestyle = "--")


            plt.plot([-2, 2], [ 0, 0], c = "#0004ffff", linewidth = 1)
            plt.plot([ 0, 0], [-3, 3], c = "#0004ffff", linewidth = 1)

            #  ref
            x1_list = torch.arange(start=-3., end=-0.15, step=0.01)
            ref__y_axis___part_1 = 0.5/(x1_list) + 0.5*x1_list
            assert _tensor_equal(y_axis___part_1, ref__y_axis___part_1)
            plt.plot(x1_list, ref__y_axis___part_1, c = "#00ff3c5f", linestyle = '-.')

            x1_list = torch.arange(start=0.15, end=3., step=0.01)
            ref__y_axis___part_2 = 0.5/(x1_list) + 0.5*x1_list
            assert _tensor_equal(y_axis___part_2, ref__y_axis___part_2)
            plt.plot(x1_list, ref__y_axis___part_2, c = "#00ff3c5f", linestyle = '-.')

            plt.show()
            pass#/test


        if "scan x1 with fixed x0, x2         case 2" and True:
            X0 = -1.
            X2 =  2.

            #  part 1, upper left
            x1_list = torch.arange(start=-2.5, end=0.3, step=0.01)
            y_axis___part_1 = torch.empty_like(x1_list)
            y_axis___part_1.fill_(torch.nan)
            for ii in range(x1_list.nelement()):
                y_axis___part_1[ii] ,_ = Aitken(x0 = X0, x1=x1_list[ii], x2 = X2, range_safety_factor=None)
                pass
            assert all_False(y_axis___part_1.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x1_list, y_axis___part_1, c = "#ff000066", linestyle = "--")

            #  part 2, lower right
            x1_list = torch.arange(start=0.7, end=3.5, step=0.01)
            y_axis___part_2 = torch.empty_like(x1_list)
            y_axis___part_2.fill_(torch.nan)
            for ii in range(x1_list.nelement()):
                y_axis___part_2[ii] ,_ = Aitken(x0 = X0, x1=x1_list[ii], x2 = X2, range_safety_factor=None)
                pass
            assert all_False(y_axis___part_2.isnan())
            from matplotlib import pyplot as plt
            plt.plot(x1_list, y_axis___part_2, c = "#ff000066", linestyle = "--")


            plt.plot([-1.5, 2.5], [ 1., 1.], c = "#0004ffff", linewidth = 1)
            plt.plot([ 0.5, 0.5], [-2., 4.], c = "#0004ffff", linewidth = 1)

            #  ref
            x1_list = torch.arange(start=-2.5, end=0.3, step=0.01)
            ref__y_axis___part_1 = 1.125/(x1_list-0.5) + 0.5*x1_list + 0.25
            assert _tensor_equal(y_axis___part_1, ref__y_axis___part_1)
            plt.plot(x1_list, ref__y_axis___part_1, c = "#00ff3c5f", linestyle = '-.')

            x1_list = torch.arange(start=0.7, end=3.5, step=0.01)
            ref__y_axis___part_2 = 1.125/(x1_list-0.5) + 0.5*x1_list + 0.25
            assert _tensor_equal(y_axis___part_2, ref__y_axis___part_2)
            plt.plot(x1_list, ref__y_axis___part_2, c = "#00ff3c5f", linestyle = '-.')

            plt.show()
            pass#/test

        return
    ____test____Aitken()
    pass





if "some simple functions" and __DEBUG_ME__() and False:
    def ____half_x():

        if "0.5*x" and False:
            def _fx_here(x:float|torch.Tensor)->float|torch.Tensor:
                return 0.5*x
            INIT_VALUE = 1.
            MANUAL_RESULT = 0.

            MAX_STEP = 10
            y_list = torch.empty(size=[MAX_STEP+1])
            y_list.fill_(torch.nan)
            x = INIT_VALUE
            y_list[0] = x
            for ii in range(MAX_STEP):
                y = _fx_here(x)
                y_list[ii+1] = y

                # tail
                x = y

                pass
            assert all_False(y_list.isnan())
            assert _tensor_equal(y_list[0], [1.])
            assert _tensor_equal(y_list[1], [0.5])

            for ii in range(MAX_STEP-2):
                assert _tensor_equal(Aitken(y_list[ii], y_list[ii+1], y_list[ii+2])[0], [MANUAL_RESULT])
                pass
            pass#/test

        if "sqrt of x" and False:
            def _fx_here(x:float|torch.Tensor)->float|torch.Tensor:
                import math
                return math.sqrt(x)
            INIT_VALUE = 2.
            MANUAL_RESULT = 1.
            # EPS = 0.00001

            MAX_STEP = 10
            y_list = torch.empty(size=[MAX_STEP+1])
            y_list.fill_(torch.nan)
            x = INIT_VALUE
            y_list[0] = x
            for ii in range(MAX_STEP):
                y = _fx_here(x)
                y_list[ii+1] = y
                # tail
                x = y

                pass
            assert all_False(y_list.isnan())
            assert _tensor_equal(y_list[0], [2.])
            assert _tensor_equal(y_list[1], [1.4142])

            aitken_result_list = torch.empty(size=[MAX_STEP-1])
            aitken_result_list.fill_(torch.nan)

            for ii in range(MAX_STEP-2):
                aitken_result = Aitken(y_list[ii], y_list[ii+1], y_list[ii+2], range_safety_factor=None)[0]
                aitken_result_list[ii] = aitken_result
                assert _tensor_equal(aitken_result, [MANUAL_RESULT], epsilon=0.05)
                pass
            assert all_False(aitken_result_list.isnan())

            from matplotlib import pyplot as plt
            plt.plot(iota(MAX_STEP+1), y_list, label = "y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list, label = "aitken")
            plt.legend()
            plt.show()
            plt.plot(iota(MAX_STEP+1), y_list.log10(), label = "log10 y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list.log10(), label = "log10 aitken")
            plt.legend()
            plt.title("y axis is log")
            plt.show()

            pass#/test

        if "pow(x, 0.9)" and False:
            def _fx_here(x:float|torch.Tensor)->float|torch.Tensor:
                import math
                return math.pow(x, 0.9)
            INIT_VALUE = 2.
            MANUAL_RESULT = 1.
            # EPS = 0.00001

            MAX_STEP = 10
            y_list = torch.empty(size=[MAX_STEP+1])
            y_list.fill_(torch.nan)
            x = INIT_VALUE
            y_list[0] = x
            for ii in range(MAX_STEP):
                y = _fx_here(x)
                y_list[ii+1] = y
                # tail
                x = y

                pass
            assert all_False(y_list.isnan())
            assert _tensor_equal(y_list[0], [2.])
            assert _tensor_equal(y_list[1], [1.8], epsilon= 0.2)

            aitken_result_list = torch.empty(size=[MAX_STEP-1])
            aitken_result_list.fill_(torch.nan)

            for ii in range(MAX_STEP-2):
                aitken_result = Aitken(y_list[ii], y_list[ii+1], y_list[ii+2], range_safety_factor=None)[0]
                aitken_result_list[ii] = aitken_result
                assert _tensor_equal(aitken_result, [MANUAL_RESULT], epsilon=0.15)
                pass
            assert all_False(aitken_result_list.isnan())


            from matplotlib import pyplot as plt
            plt.plot(iota(MAX_STEP+1), y_list, label = "y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list, label = "aitken")
            plt.legend()
            plt.show()
            plt.plot(iota(MAX_STEP+1), y_list.log10(), label = "log10 y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list.log10(), label = "log10 aitken")
            plt.legend()
            plt.title("y axis is log")
            plt.show()

            pass#/test

        if "pow(x, 2)         Aitken method is adaptive. good." and True:
            def _fx_here(x:float|torch.Tensor)->float|torch.Tensor:
                import math
                return math.pow(x, 2)
            INIT_VALUE = 2.
            MANUAL_RESULT = 1.
            # EPS = 0.00001

            MAX_STEP = 5
            y_list = torch.empty(size=[MAX_STEP+1])
            y_list.fill_(torch.nan)
            x = INIT_VALUE
            y_list[0] = x
            for ii in range(MAX_STEP):
                y = _fx_here(x)
                y_list[ii+1] = y
                # tail
                x = y

                pass
            assert all_False(y_list.isnan())
            assert _tensor_equal(y_list[0], [2.])
            assert _tensor_equal(y_list[1], [4.], epsilon= 0.2)
            for ii in range(y_list.nelement()-1):
                assert y_list[ii]<y_list[ii+1]
                pass

            aitken_result_list = torch.empty(size=[MAX_STEP-1])
            aitken_result_list.fill_(torch.nan)
            for ii in range(MAX_STEP-2):
                aitken_result = Aitken(y_list[ii], y_list[ii+1], y_list[ii+2], range_safety_factor=None)[0]
                aitken_result_list[ii] = aitken_result
                # assert _tensor_equal(aitken_result, [MANUAL_RESULT], epsilon=0.15) not for this test
                pass
            assert all_False(aitken_result_list.isnan())


            #  although this plot doesn't say too much.
            from matplotlib import pyplot as plt
            plt.plot(iota(MAX_STEP+1), y_list, label = "y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list, label = "aitken")
            plt.legend()
            plt.show()
            plt.plot(iota(MAX_STEP+1), y_list.log10(), label = "log10 y")
            plt.plot(iota(MAX_STEP-1)+2, aitken_result_list.log10(), label = "log10 aitken")
            plt.legend()
            plt.title("y axis is log")
            plt.show()

            pass#/test









        return
    ____half_x()
    pass

if "iteration with Aitken" and __DEBUG_ME__() and True:
    def ____test____iteration_with_Aitken():

        if "sqrt of x" and True:
            def _fx_here(x:float|torch.Tensor)->float|torch.Tensor:
                import math
                return math.sqrt(x)
            INIT_VALUE = 2. 
            MANUAL_RESULT = 1.

            MAX_STEP = 8
            assert MAX_STEP%2 == 0
            
            #  without aitken
            #  without aitken
            y_list___without_aitken = torch.empty(size=[MAX_STEP+1])
            y_list___without_aitken.fill_(torch.nan)
            x = INIT_VALUE
            y_list___without_aitken[0] = x
            for ii in range(MAX_STEP):
                y = _fx_here(x)
                y_list___without_aitken[ii+1] = y

                # tail
                x = y
                pass
            assert all_False(y_list___without_aitken.isnan())
            assert _tensor_equal(y_list___without_aitken[0], [2.])
            assert _tensor_equal(y_list___without_aitken[1], [1.4142])


            # with aitken
            # with aitken
            y_list___with_aitken = torch.empty(size=(MAX_STEP//2, 3))
            y_list___with_aitken.fill_(torch.nan)
            x = INIT_VALUE
            for ii_big in range(MAX_STEP//2):
                x0 = x
                x1 = _fx_here(x0)
                x2 = _fx_here(x1)
                y_list___with_aitken[ii_big, 0] = x0
                y_list___with_aitken[ii_big, 1] = x1
                y_list___with_aitken[ii_big, 2] = x2
                # tail
                x = Aitken(x0, x1, x2, range_safety_factor=None)[0]
                pass
            assert all_False(y_list___with_aitken.isnan())
            assert _tensor_equal(y_list___with_aitken[0], [2., 2**0.5, 2**0.25])


            from matplotlib import pyplot as plt
            x_axis = iota(MAX_STEP+1)
            plt.plot(x_axis, y_list___without_aitken, label = "no aitken", c = "#EA7D00")
            for ii_line in range(y_list___with_aitken.shape[0]):
                plt.plot(x_axis[ii_line*2:ii_line*2+3], y_list___with_aitken[ii_line], c = "#007F06", linestyle = '-.')
                pass
            plt.show()

            plt.plot(x_axis, y_list___without_aitken.log10(), label = "no aitken", c = "#EA7D00")
            for ii_line in range(y_list___with_aitken.shape[0]):
                plt.plot(x_axis[ii_line*2:ii_line*2+3], y_list___with_aitken[ii_line].log10(), c = "#007F06", linestyle = '-.')
                pass
            plt.title("y axis is log 10")
            plt.show()

            pass#/test



        1w有空了加一个真的神经网络的情况。
        1w有空了加一个真的神经网络的情况。
        1w有空了加一个真的神经网络的情况。
        1w有空了加一个真的神经网络的情况。
        还需要额外加一个保守参数，不然特殊情况有可能会飞出去。




        return
    ____test____iteration_with_Aitken()
    pass



            








































