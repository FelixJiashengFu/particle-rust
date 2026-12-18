use std::cell::RefCell;

use serde::ser::{
    Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};

use super::{format_map_key, FiniteSerialize, PathSegment};

pub struct FiniteCompound<'a, C> {
    inner: C,
    path: &'a RefCell<Vec<PathSegment>>,
    index: usize,
    pending_key: Option<String>,
}

impl<'a, C> FiniteCompound<'a, C> {
    pub(super) fn new(inner: C, path: &'a RefCell<Vec<PathSegment>>) -> Self {
        Self {
            inner,
            path,
            index: 0,
            pending_key: None,
        }
    }
}

impl<C: SerializeSeq> SerializeSeq for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_element(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTuple> SerializeTuple for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_element(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTupleStruct> SerializeTupleStruct for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_field(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeTupleVariant> SerializeTupleVariant for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let idx = self.index;
        self.index += 1;
        self.path.borrow_mut().push(PathSegment::Index(idx));
        let res = self.inner.serialize_field(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeMap> SerializeMap for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_key<T: ?Sized + Serialize>(
        &mut self,
        key: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.pending_key = Some(format_map_key(key));
        self.inner.serialize_key(&FiniteSerialize {
            value: key,
            path: self.path,
        })
    }

    fn serialize_value<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        let pushed = self.pending_key.take();
        if let Some(ref key) = pushed {
            self.path.borrow_mut().push(PathSegment::Field(key.clone()));
        }
        let res = self.inner.serialize_value(&FiniteSerialize {
            value,
            path: self.path,
        });
        if pushed.is_some() {
            self.path.borrow_mut().pop();
        }
        res
    }

    fn serialize_entry<K: ?Sized + Serialize, V: ?Sized + Serialize>(
        &mut self,
        key: &K,
        value: &V,
    ) -> std::result::Result<(), Self::Error> {
        let key_str = format_map_key(key);
        self.inner.serialize_key(&FiniteSerialize {
            value: key,
            path: self.path,
        })?;
        self.path.borrow_mut().push(PathSegment::Field(key_str));
        let res = self.inner.serialize_value(&FiniteSerialize {
            value,
            path: self.path,
        });
        self.path.borrow_mut().pop();
        res
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeStruct> SerializeStruct for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.path
            .borrow_mut()
            .push(PathSegment::Field(key.to_string()));
        let res = self.inner.serialize_field(
            key,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        );
        self.path.borrow_mut().pop();
        res
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.inner.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}

impl<C: SerializeStructVariant> SerializeStructVariant for FiniteCompound<'_, C> {
    type Ok = C::Ok;
    type Error = C::Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> std::result::Result<(), Self::Error> {
        self.path
            .borrow_mut()
            .push(PathSegment::Field(key.to_string()));
        let res = self.inner.serialize_field(
            key,
            &FiniteSerialize {
                value,
                path: self.path,
            },
        );
        self.path.borrow_mut().pop();
        res
    }

    fn skip_field(&mut self, key: &'static str) -> std::result::Result<(), Self::Error> {
        self.inner.skip_field(key)
    }

    fn end(self) -> std::result::Result<Self::Ok, Self::Error> {
        self.inner.end()
    }
}
