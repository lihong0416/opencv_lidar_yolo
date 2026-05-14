import copy


def shallow_copy(source: object, target: object) -> None:
    # 获取目标对象的全部可赋值属性名（支持dataclass/slots/普通类）
    target_attrs = set()
    # 1. 普通类 (__dict__)
    if hasattr(target, "__dict__"):
        target_attrs.update(vars(target).keys())
    # 2. dataclass/slots
    target_slots = set()
    for cls in target.__class__.__mro__:
        if hasattr(cls, "__slots__"):
            s = cls.__slots__
            if isinstance(s, str):
                target_slots.add(s)
            else:
                target_slots.update(s)
    target_attrs.update(target_slots)
    # 3. 可选：也可以用 dir(target) 进一步拓展，但建议只限于上述属性

    # 拷贝源对象的属性（支持普通类/dataclass/slots）
    src_attrs = set()
    if hasattr(source, "__dict__"):
        src_attrs.update(vars(source).keys())
    for cls in source.__class__.__mro__:
        if hasattr(cls, "__slots__"):
            s = cls.__slots__
            if isinstance(s, str):
                src_attrs.add(s)
            else:
                src_attrs.update(s)

    # 只复制目标有的、源也有的同名属性
    shared_attrs = target_attrs & src_attrs
    for attr in shared_attrs:
        try:
            value = getattr(source, attr)
            setattr(target, attr, value)
        except Exception:
            # 类型不兼容/只读属性会跳过
            pass

def deep_copy(source: object, target: object) -> None:
    for attr in vars(source):
        try:
            value = getattr(source, attr)
            setattr(target, attr, copy.deepcopy(value))
        except AttributeError:
            pass