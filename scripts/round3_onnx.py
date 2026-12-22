"""Чтение последней проекции локальной модели PP-OCRv4 без изменения файла."""
import numpy as np


def integer(data, p):
    value = shift = 0
    while True:
        b = data[p]
        p += 1
        value |= (b & 127) << shift
        if b < 128:
            return value,p
        shift += 7


def fields(data):
    p = 0
    while p < len(data):
        start = p
        key,p = integer(data,p)
        kind = key & 7
        if kind == 0:
            value,p = integer(data,p)
        elif kind in (1,2,5):
            n = {1:8,5:4}.get(kind)
            if kind==2:
                n,p = integer(data,p)
            value = data[p:p+n]
            p += n
        else:
            raise ValueError("Неподдерживаемое поле модели")
        yield key>>3, value, data[start:p]


def values(data, key):
    return [v for k,v,_ in fields(data) if k==key]



def varint(number):
    data = bytearray()
    while number >= 128:
        data.append((number & 127)|128)
        number >>= 7
    return bytes(data)+bytes([number])


def block(k,data):
    return varint(k*8+2)+varint(len(data))+data


def extract(data):
    # ONNX ModelProto.graph, GraphProto.node, NodeProto.input/output и Constant.value.
    graph, = values(data,7)
    nodes = values(graph,1)
    mul,add,softmax = nodes[-3:]
    if [values(n,4)[0] for n in nodes[-3:]] != [b"MatMul",b"Add",b"Softmax"]:
        raise ValueError("Ожидалась проекция CTC из PP-OCRv4")
    features,weight = values(mul,1)
    bias = values(add,1)[1]
    params = {}
    for n in nodes:
        output = values(n,2)
        if output and output[0] in (weight,bias) and values(n,4)==[b"Constant"]:
            tensor = values(values(n,5)[0],5)[0]
            if values(tensor,2)!=[1]:
                raise ValueError("Ожидался float32")
            params[output[0]]=np.frombuffer(values(tensor,9)[0],dtype="<f4").reshape(values(tensor,1))
    w,b = params[weight],params[bias]
    if w.shape != (120,6625) or b.shape != (6625,):
        raise ValueError("Размеры слоя изменились")
    # Добавляем выход признаков в памяти. Исходная сеть и файл остаются без изменений.
    shape = block(1,b"")+block(1,b"")+block(1,b"\x08"+varint(w.shape[0]))
    info = block(1,features)+block(2,block(1,b"\x08\x01"+block(2,shape)))
    model = b"".join(block(7,graph+block(12,info)) if k==7 else raw for k,v,raw in fields(data))
    return model,w,b

