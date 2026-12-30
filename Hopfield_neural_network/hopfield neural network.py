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

import random
import torch

def __DEBUG_ME__()->bool:
    return __name__ == "__main__"
def _line_():
    caller_s_frame = sys._getframe(1)
    caller_s_line_number = caller_s_frame.f_lineno
    assert caller_s_line_number is not None
    return caller_s_line_number#######










def gen_answer(dim:int)->torch.Tensor:
    '''return answer'''
    return rand_sign(size=[dim], dtype=torch.float32)
if "test" and __DEBUG_ME__() and False:
    def ____test____gen_answer():
        for _ii in range(66):
            assert _either_1_or_neg1(gen_answer(random.randint(2,100)))
            pass#for _ii
        return
    ____test____gen_answer()
    pass

def random_init_for_hopfield_network(dim:int)->torch.Tensor:
    '''return random_init'''
    return rand_sign(size=[dim], dtype=torch.float32)#the same as function gen_answer
# the same as function gen_answer. No test needed.






def calc_the_matrix(answer:torch.Tensor)->torch.Tensor:
    assert answer.shape.__len__() == 1
    assert _either_1_or_neg1(answer)
    dim = answer.shape[0]
    iota_of_dim = iota(dim)

    answer___1_d = answer.reshape(shape=[1,  dim])
    answer___d_1 = answer.reshape(shape=[dim,  1])

    result___d_d = answer___d_1@answer___1_d
    assert _tensor_shape_check(result___d_d, dim, dim)
    result___d_d[iota_of_dim, iota_of_dim] = 0.
    assert result___d_d.eq(result___d_d.T).all()

    return result___d_d
if "test" and __DEBUG_ME__() and False:
    def ____test____calc_the_matrix():
        assert _tensor_equal(calc_the_matrix(torch.tensor([1.,  1])), [ [0.,  1], 
                                                                        [1.,  0]])
        assert _tensor_equal(calc_the_matrix(torch.tensor([1., -1])), [ [0., -1], 
                                                                        [-1., 0]])

        assert _tensor_equal(calc_the_matrix(torch.tensor([1., -1, 1])), [  [0.,  -1,   1], 
                                                                            [-1.,  0,  -1],
                                                                            [ 1,  -1,   0],])

        assert _tensor_equal(calc_the_matrix(torch.tensor([-1., -1, 1])), [ [0.,   1,  -1], 
                                                                            [ 1.,  0,  -1],
                                                                            [-1,  -1,   0],])
        # maybe more??
        return
    ____test____calc_the_matrix()
    pass






def update_state___index(current_state:torch.Tensor, matrix:torch.Tensor, 
        index:int|None = None)->torch.Tensor:
    '''return next_state    \n
    set index to None to update a random bit.'''
    assert current_state.shape.__len__() == 1
    assert matrix.shape.__len__() == 2
    assert current_state.shape[0] == matrix.shape[0]
    assert matrix.shape[0] == matrix.shape[1]
    dim = current_state.shape[0]
    assert _either_1_or_neg1(current_state)
    
    if index is None:
        index = random.randint(0, dim-1)
        pass
    
    update_this_bit = matrix[index].dot(current_state)
    update_this_bit = update_this_bit.gt(0.)##################???????????????????
    update_this_bit = update_this_bit.to(torch.float32)*2.-1.
    result = current_state.detach().clone()
    result[index] = update_this_bit
    return result
if "test" and __DEBUG_ME__() and False:
    def ____test____update_state___index():
        matrix=calc_the_matrix(answer=torch.Tensor([1., 1,  1,  1]))
        assert _tensor_equal(matrix, [  [0.,  1,   1,   1], 
                                        [1.,  0,   1,   1], 
                                        [1.,  1,   0,   1],
                                        [1.,  1,   1,   0],])
        current_state = torch.Tensor(       [1., 1,  1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., 1,  1,  1])

        current_state = torch.Tensor(       [1., 1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., 1, -1,  1])

        current_state = torch.Tensor(       [1., -1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., -1, -1, -1])

        current_state = torch.Tensor(       [-1., -1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [-1., -1, -1, -1])


        matrix=calc_the_matrix(answer=torch.Tensor([1., -1,  1,  1]))
        assert _tensor_equal(matrix, [  [0.,  -1,    1,    1], 
                                        [-1.,  0,   -1,   -1], 
                                        [1.,  -1,    0,    1],
                                        [1.,  -1,    1,    0],])
        current_state = torch.Tensor(       [1., 1,  1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., 1,  1,  1])

        current_state = torch.Tensor(       [1., 1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., 1, -1, -1])

        current_state = torch.Tensor(       [1., -1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [1., -1, -1,  1])

        current_state = torch.Tensor(       [-1., -1, -1, -1])
        next_state = update_state___index(current_state=current_state, matrix=matrix, index = 3)
        assert _tensor_equal(next_state,    [-1., -1, -1, -1])

        return 
    ____test____update_state___index()
    pass
    





def update_state___all(current_state:torch.Tensor, matrix:torch.Tensor, )->torch.Tensor:
    '''return next_state'''
    assert current_state.shape.__len__() == 1
    assert matrix.shape.__len__() == 2
    assert current_state.shape[0] == matrix.shape[0]
    assert matrix.shape[0] == matrix.shape[1]
    dim = current_state.shape[0]
    assert _either_1_or_neg1(current_state)
    
    new_result___d = matrix@current_state
    new_result___d = new_result___d.gt(0.)##################???????????????????
    new_result___d = new_result___d.to(torch.float32)*2.-1.

    return new_result___d








if "test" and __DEBUG_ME__() and True:
    def ____test____update_state___all():
        if "1,1,1,1,     2 symmetric converge path, 1 oscillate circle." and False:

            matrix=calc_the_matrix(answer=torch.Tensor([1., 1,  1,  1]))
            assert _tensor_equal(matrix, [  [0.,  1,   1,   1], 
                                            [1.,  0,   1,   1], 
                                            [1.,  1,   0,   1],
                                            [1.,  1,   1,   0],])
            current_state = torch.Tensor(       [1., 1,  1,  1])   # 0 -> 0   converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [1., 1,  1,  1])

            current_state = torch.Tensor(       [1., 1,  1, -1])   # -1 -> 0   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [1., 1,  1,  1])

            current_state = torch.Tensor(       [1., 1, -1, -1])   # -2 -> -2,  but oscillate
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1,  1,  1])

            current_state = torch.Tensor(       [ 1., -1, -1, -1]) # -3 -> -4   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1., -1, -1, -1])

            current_state = torch.Tensor(       [-1., -1, -1, -1]) # -4 -> -4   converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1., -1, -1, -1])
            pass#/test

        if "1,1,1,-1,    2 symmetric converge path, 1 oscillate circle." and False:
            matrix=calc_the_matrix(answer=torch.Tensor([1., 1,  1, -1]))
            assert _tensor_equal(matrix, [  [0.,   1,    1,   -1], 
                                            [1.,   0,    1,   -1], 
                                            [1.,   1,    0,   -1],
                                            [-1., -1,   -1,    0],])
            current_state = torch.Tensor(       [ 1., 1,  1,  1]) # 0 0 -> 0 -1   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [ 1., 1,  1, -1])

            current_state = torch.Tensor(       [ 1., 1, -1,  1]) # -1 0 -> -2 -1   2 step oscillate
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1,  1, -1])

            current_state = torch.Tensor(       [ 1.,-1, -1,  1]) # -2 0 -> -3 0   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1, -1,  1])

            current_state = torch.Tensor(       [-1.,-1, -1,  1]) # -3 0 -> -3 0    converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1, -1,  1]) 



            current_state = torch.Tensor(       [ 1., 1,  1, -1]) # 0 -1 -> 0 -1    converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [ 1., 1,  1, -1])

            current_state = torch.Tensor(       [ 1., 1, -1, -1]) # -1 -1 -> 0 -1   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [ 1., 1,  1, -1])

            current_state = torch.Tensor(       [ 1.,-1, -1, -1]) # -2 -1 -> -1 0   2 step oscillate
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1., 1,  1,  1])

            current_state = torch.Tensor(       [-1.,-1, -1, -1]) # -3 -1 -> -3 0   then converge
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1, -1,  1])  
            pass#/test











        if "1,1,-1,-1,   2 symmetric converge path, 1 oscillate circle." and True:
            matrix=calc_the_matrix(answer=torch.Tensor([1., 1, -1, -1]))
            assert _tensor_equal(matrix, [  [0.,   1,   -1,   -1], 
                                            [1.,   0,   -1,   -1], 
                                            [-1., -1,    0,    1],
                                            [-1., -1,    1,    0],])
            current_state = torch.Tensor(       [ 1., 1,  1,  1]) # 0 0 -> -2 -2  
            next_state = update_state___all(current_state=current_state, matrix=matrix)
            assert _tensor_equal(next_state,    [-1.,-1, -1, -1])

            # maybe later.
            pass#/test

        return 
    ____test____update_state___all()
    pass

    





def accuracy_measure(current_state:torch.Tensor, answer:torch.Tensor)->float:
    assert _either_1_or_neg1(current_state)
    assert _either_1_or_neg1(answer)
    assert current_state.shape.__len__() == 1
    assert current_state.shape == answer.shape
    ori_same_count = current_state.eq(answer).to(torch.int32).sum()
    ori_rate = ori_same_count.to(torch.float32).item()/current_state.shape[0]
    if ori_rate<0.5:
        result = 1.-ori_rate
        pass
    else:
        result = ori_rate
        pass
    assert False, "untested"
    return result
if "real test" and __DEBUG_ME__() and False:
    def ____test____accuracy_measure():
        assert False, "untested"
        return
    ____test____accuracy_measure()
    pass

    

1w
这个暂停了。
可能的后续有，
1，检测所有可能的路径。
对于一个总共n维的情况，根据对称性，可以只检测答案里面正1大于等于负1的情况。
也就是，matrix总共只有大概n/2种。
只可能得到震荡，收敛。
如果一次变化，符号刚好全部取反，是否算震荡，还是算收敛，重新想一下。
还有就是，符号的个数保持，但是具体在哪一个位置，有变化，这个算震荡还是收敛。
其他就是比较常规的情况了。
收敛也肯定是对称的。

2，对应不同的多个answer的matrix，如果混合一下，会如何，如何能得到特定的收敛方向？
暂时没有思路。可能需要一个准确率自动计算的什么，也可能还需要更多的统计。












if "real test" and __DEBUG_ME__() and True:
    def ____real_test____():



        
        return
    ____real_test____()
    pass











