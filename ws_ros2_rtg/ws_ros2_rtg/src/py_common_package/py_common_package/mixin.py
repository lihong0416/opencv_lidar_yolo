class ReprMixin:  
    def __repr__(self):  
        fields = ", ".join(  
            f"{key}={getattr(self, key)!r}" for key in self.__table__.columns.keys()  
        )  
        return f"{self.__class__.__name__}@{hex(id(self))}({fields})"