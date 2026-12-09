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







'''1st order'''
'''1st order'''
'''1st order'''

def _fx_order_1_(input:float)->float:
    result = (input-2.)*(input+1.)
    return result
def _fx_order_1___polynomial(input:float)->float:
    result = input*input-input-2.
    return result
def _fx_order_1___grad(input:float)->float:
    result = 2.*input-1.
    return result
INIT_VALUE__fx_order_1_ = 3.
TARGET_VALUE__fx_order_1_ = 2.
assert _tensor_equal([_fx_order_1_(TARGET_VALUE__fx_order_1_)], [0.])
for _ii in range(33):
    input = random.random()*5.
    assert _tensor_equal([_fx_order_1_(input)], [_fx_order_1___polynomial(input)])

    secant = (_fx_order_1_(input+0.1)-_fx_order_1_(input-0.1))/0.2#notice the symmetric
    grad = _fx_order_1___grad(input)
    assert _tensor_equal([secant], [grad])
    pass
#THRESHOLD = abs(_fx_order_1_(TARGET_VALUE__fx_order_1_+0.00001)) the grad there is 3


if "Newton method" and False:
    MAX_STEP = 8
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    xx = INIT_VALUE__fx_order_1_
    path[0] = xx
    for ii_step in range(MAX_STEP):
        fx = _fx_order_1_(xx)
        grad = _fx_order_1___grad(xx)
        xx_next = xx - fx/grad
        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        pass

    assert all_False(path.isnan())
    flag_already_finish = (path-TARGET_VALUE__fx_order_1_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 3
    pass#/test

if "Newton method, but parallel segment ver" and False:
    MAX_STEP = 15
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    xx = INIT_VALUE__fx_order_1_
    path[0] = xx
    grad = _fx_order_1___grad(xx)#only calc once.
    for ii_step in range(MAX_STEP):
        fx = _fx_order_1_(xx)
        xx_next = xx - fx/grad
        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        pass

    assert all_False(path.isnan())
    flag_already_finish = (path-TARGET_VALUE__fx_order_1_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 10
    pass#/test

if "Newton method, but very bad init value" and False:
    MAX_STEP = 22
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    step_length_list = torch.empty(size=[MAX_STEP], dtype=torch.float64)
    step_length_list.fill_(torch.nan)
    grad_list = torch.empty(size=[MAX_STEP], dtype=torch.float64)
    grad_list.fill_(torch.nan)
    xx = 0.51
    path[0] = xx

    fx = _fx_order_1_(xx)
    for ii_step in range(MAX_STEP):
        if abs(fx)<0.0001:
            break

        grad = _fx_order_1___grad(xx)
        grad_list[ii_step] = grad

        step_length_factor = 1.
        while True:
            xx_next = xx - step_length_factor*fx/grad
            fx_next = _fx_order_1_(xx_next)
            if abs(fx_next) < abs(fx):
                step_length_list[ii_step] = step_length_factor
                break
            # tail
            step_length_factor *= 0.5
            pass

        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        fx = fx_next
        pass

    assert all_False(path[:ii_step+1].isnan())
    assert all_False(step_length_list[:ii_step].isnan())
    assert all_False(grad_list[:ii_step].isnan())
    path = path[:ii_step+1].detach()
    step_length_list = step_length_list[:ii_step].detach()
    grad_list = grad_list[:ii_step].detach()
    assert all_False(path.isnan())
    assert all_False(step_length_list.isnan())
    assert all_False(grad_list.isnan())

    flag_already_finish = (path-TARGET_VALUE__fx_order_1_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 4
    pass#/test

if "Newton method, but no grad" and False:
    MAX_STEP = 8
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    pseudo_grad_list = torch.empty(size=[MAX_STEP], dtype=torch.float64)
    pseudo_grad_list.fill_(torch.nan)
    grad_list = torch.empty(size=[MAX_STEP], dtype=torch.float64)
    grad_list.fill_(torch.nan)

    xx = INIT_VALUE__fx_order_1_
    path[0] = xx
    for ii_step in range(MAX_STEP):
        fx = _fx_order_1_(xx)
        pseudo_grad = (_fx_order_1_(xx+0.1)-_fx_order_1_(xx-0.1))/0.2
        xx_next = xx - fx/pseudo_grad


        path[ii_step+1] = xx_next
        pseudo_grad_list[ii_step] = pseudo_grad
        grad_list[ii_step] = _fx_order_1___grad(xx)
        # tail
        xx = xx_next
        pass

    assert all_False(path.isnan())
    assert all_False(pseudo_grad_list.isnan())
    assert all_False(grad_list.isnan())
    assert _tensor_equal(pseudo_grad_list, grad_list)
    flag_already_finish = (path-TARGET_VALUE__fx_order_1_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 3
    pass#/test















'''2nd order'''
'''2nd order'''
'''2nd order'''
def _fx_order_2_(input:float)->float:
    result = (input-2.)*(input-2.)*(input+1.)
    return result
def _fx_order_2___polynomial(input:float)->float:
    result = input*input*input - 3.*input*input + 4.
    return result
def _fx_order_2___grad(input:float)->float:
    result = 3.*input*input - 6.*input
    return result
def _fx_order_2___grad_grad(input:float)->float:
    result = 6.*input - 6.
    return result
INIT_VALUE__fx_order_2_ = 3.
TARGET_VALUE__fx_order_2_ = 2.
assert _tensor_equal([_fx_order_1_(TARGET_VALUE__fx_order_1_)], [0.])
for _ii in range(33):
    input = random.random()*5.
    assert _tensor_equal([_fx_order_1_(input)], [_fx_order_1___polynomial(input)])

    secant = (_fx_order_1_(input+0.1)-_fx_order_1_(input-0.1))/0.2#notice the symmetric
    grad = _fx_order_1___grad(input)
    assert _tensor_equal([secant], [grad])
    pass
#THRESHOLD = abs(_fx_order_2_(TARGET_VALUE__fx_order_2_+0.001))#3e-6


if "Newton method" and False:
    MAX_STEP = 20
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    xx = INIT_VALUE__fx_order_2_
    path[0] = xx
    for ii_step in range(MAX_STEP):
        fx = _fx_order_2_(xx)
        grad = _fx_order_2___grad(xx)
        xx_next = xx - fx/grad
        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        pass

    assert all_False(path.isnan())
    flag_already_finish = (path-TARGET_VALUE__fx_order_2_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 14
    pass#/test

if "Newton method, but with the m factor" and False:
    MAX_STEP = 20
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    xx = INIT_VALUE__fx_order_2_
    path[0] = xx
    for ii_step in range(MAX_STEP):
        fx = _fx_order_2_(xx)
        grad = _fx_order_2___grad(xx)
        if grad == 0.:
            break
        xx_next = xx - 2.*fx/grad#the 2. is bc it's a double root
        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        pass

    assert all_False(path[:ii_step+1].isnan())
    path = path[:ii_step+1]
    assert all_False(path.isnan())

    flag_already_finish = (path-TARGET_VALUE__fx_order_2_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 3
    pass#/test

if "Newton method, but fx/f'x trick." and False:
    def new_fx_fx_order_2_(input:float)->tuple[bool, float|None]:
        '''return already_finished, result'''
        numerator = _fx_order_2_(input)
        denominator = _fx_order_2___grad(input)
        if abs(numerator)<0.000001:
            return True, None

        result = numerator/denominator
        return False, result

    MAX_STEP = 20
    path = torch.empty(size=[MAX_STEP+1], dtype=torch.float64)
    path.fill_(torch.nan)
    xx = INIT_VALUE__fx_order_2_
    path[0] = xx
    for ii_step in range(MAX_STEP):
        _fx__tuple = new_fx_fx_order_2_(xx)
        if _fx__tuple[0]:
            break

        fx = _fx__tuple[1]

        fake_grad = (new_fx_fx_order_2_(xx+0.05)[1]-new_fx_fx_order_2_(xx-0.05)[1])/0.1 # It should be the real grad, but this is only a rough test.
        xx_next = xx - fx/fake_grad
        path[ii_step+1] = xx_next
        # tail
        xx = xx_next
        pass

    assert all_False(path[:ii_step+1].isnan())
    path = path[:ii_step+1]
    assert all_False(path.isnan())

    flag_already_finish = (path-TARGET_VALUE__fx_order_2_).abs().lt(0.0001)
    first_almost_there = flag_already_finish.to(torch.int8).argmax()
    assert first_almost_there == 3
    pass#/test

















