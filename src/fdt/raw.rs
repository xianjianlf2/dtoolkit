// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 <LICENSE-APACHE or
// https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Low-level token cursors over `dt_struct`.
//!
//! Events store `u32` offsets and lengths without lifetimes so UTF-8 decoding
//! and `dt_strings` lookups stay lazy and iterators remain compact.

use zerocopy::FromBytes;

use super::{
    FDT_BEGIN_NODE, FDT_END, FDT_END_NODE, FDT_PROP, FDT_TAGSIZE, Fdt, FdtProperty,
    FdtPropertyHeader, FdtToken,
};
use crate::error::{FdtErrorKind, FdtParseError};

fn checked_u32(val: usize, kind: FdtErrorKind, offset: usize) -> Result<u32, FdtParseError> {
    u32::try_from(val).map_err(|_| FdtParseError::new(kind, offset))
}

/// A parsed `FDT_BEGIN_NODE` tag (name not UTF-8 validated).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawBeginNode {
    offset: u32,
    name_len: u32,
}

impl RawBeginNode {
    pub(crate) const fn offset(self) -> usize {
        self.offset as usize
    }

    pub(crate) const fn name_offset(self) -> usize {
        self.offset as usize + FDT_TAGSIZE
    }

    pub(crate) fn name_bytes(self, fdt: Fdt<'_>) -> &[u8] {
        let start = self.name_offset();
        &fdt.data[start..start + self.name_len as usize]
    }

    pub(crate) fn name(self, fdt: Fdt<'_>) -> &str {
        core::str::from_utf8(self.name_bytes(fdt)).expect("Fdt should be valid")
    }

    pub(crate) fn next_offset(self) -> usize {
        Fdt::align_tag_offset(self.name_offset() + self.name_len as usize + 1)
    }
}

/// A parsed `FDT_PROP` tag (name not resolved in `dt_strings`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawProperty {
    offset: u32,
    nameoff: u32,
    len: u32,
}

impl RawProperty {
    pub(crate) fn new(
        fdt: Fdt<'_>,
        offset: usize,
        nameoff: u32,
        len: u32,
    ) -> Result<Self, FdtParseError> {
        let offset_u32 = checked_u32(offset, FdtErrorKind::InvalidOffset, offset)?;
        let value_offset = offset + size_of::<FdtPropertyHeader>();
        if value_offset
            .checked_add(len as usize)
            .is_none_or(|end| end > fdt.data.len())
        {
            return Err(FdtParseError::new(
                FdtErrorKind::InvalidLength,
                value_offset,
            ));
        }
        Ok(Self {
            offset: offset_u32,
            nameoff,
            len,
        })
    }

    pub(crate) const fn offset(self) -> usize {
        self.offset as usize
    }

    pub(crate) const fn nameoff(self) -> u32 {
        self.nameoff
    }

    pub(crate) const fn value_offset(self) -> usize {
        self.offset as usize + size_of::<FdtPropertyHeader>()
    }

    pub(crate) fn value(self, fdt: Fdt<'_>) -> &[u8] {
        let start = self.value_offset();
        &fdt.data[start..start + self.len as usize]
    }

    pub(crate) fn name(self, fdt: Fdt<'_>) -> &str {
        fdt.string(self.nameoff as usize)
            .expect("Fdt should be valid")
    }

    pub(crate) fn to_property(self, fdt: Fdt<'_>) -> FdtProperty<'_> {
        FdtProperty {
            name: self.name(fdt),
            value: self.value(fdt),
        }
    }

    pub(crate) fn next_offset(self) -> usize {
        Fdt::align_tag_offset(self.value_offset() + self.len as usize)
    }
}

/// A non-`NOP` token in `dt_struct`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RawFdtEvent {
    BeginNode(RawBeginNode),
    Property(RawProperty),
    EndNode(u32),
    End(u32),
}

impl RawFdtEvent {
    pub(crate) const fn offset(self) -> usize {
        match self {
            Self::BeginNode(n) => n.offset(),
            Self::Property(p) => p.offset(),
            Self::EndNode(off) | Self::End(off) => off as usize,
        }
    }

    pub(crate) fn next_offset(self) -> usize {
        match self {
            Self::BeginNode(n) => n.next_offset(),
            Self::Property(p) => p.next_offset(),
            Self::EndNode(off) | Self::End(off) => off as usize + FDT_TAGSIZE,
        }
    }
}

/// A non-`NOP` token yielded by [`RawSubtreeCursor`] (never `FDT_END`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum RawSubtreeEvent {
    BeginNode(RawBeginNode),
    Property(RawProperty),
    EndNode,
}

/// Offset-only cursor over `dt_struct`, shared by read-only and mutable
/// iterators.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawTokenCursor {
    offset: u32,
}

impl RawTokenCursor {
    pub(crate) fn new(offset: usize) -> Self {
        Self {
            offset: u32::try_from(offset).expect("Fdt should be valid"),
        }
    }

    pub(crate) const fn offset(self) -> usize {
        self.offset as usize
    }

    fn peek_inner(self, fdt: Fdt<'_>, props_allowed: bool) -> Result<RawFdtEvent, FdtParseError> {
        let mut offset = self.offset as usize;
        loop {
            match fdt.read_token(offset)? {
                FdtToken::Nop => offset += FDT_TAGSIZE,
                FdtToken::BeginNode => {
                    let offset_u32 = checked_u32(offset, FdtErrorKind::InvalidOffset, offset)?;
                    let name_start = offset + FDT_TAGSIZE;
                    let end = fdt.find_string_end(name_start)?;
                    let name_len = end - name_start - 1;
                    return Ok(RawFdtEvent::BeginNode(RawBeginNode {
                        offset: offset_u32,
                        name_len: checked_u32(name_len, FdtErrorKind::InvalidLength, name_start)?,
                    }));
                }
                FdtToken::Prop => {
                    if !props_allowed {
                        return Err(FdtParseError::new(FdtErrorKind::BadToken(FDT_PROP), offset));
                    }
                    let (header, _) = FdtPropertyHeader::ref_from_prefix(
                        fdt.data_at_offset(offset)?,
                    )
                    .map_err(|_e| FdtParseError::new(FdtErrorKind::InvalidLength, offset))?;
                    let prop = RawProperty::new(fdt, offset, header.nameoff(), header.len())?;
                    return Ok(RawFdtEvent::Property(prop));
                }
                FdtToken::EndNode => {
                    let offset_u32 = checked_u32(offset, FdtErrorKind::InvalidOffset, offset)?;
                    return Ok(RawFdtEvent::EndNode(offset_u32));
                }
                FdtToken::End => {
                    let offset_u32 = checked_u32(offset, FdtErrorKind::InvalidOffset, offset)?;
                    return Ok(RawFdtEvent::End(offset_u32));
                }
            }
        }
    }

    fn next_inner(
        &mut self,
        fdt: Fdt<'_>,
        props_allowed: bool,
    ) -> Result<RawFdtEvent, FdtParseError> {
        let event = self.peek_inner(fdt, props_allowed)?;
        let next = event.next_offset();
        self.offset = checked_u32(next, FdtErrorKind::InvalidOffset, next)?;
        Ok(event)
    }

    /// Reads the next non-`NOP` token and advances past it.
    pub(crate) fn next(&mut self, fdt: Fdt<'_>) -> Result<RawFdtEvent, FdtParseError> {
        self.next_inner(fdt, true)
    }

    /// Consumes an `FDT_BEGIN_NODE` (skipping leading `NOP`s) and stops at its
    /// body.
    pub(crate) fn enter_node(&mut self, fdt: Fdt<'_>) -> Result<RawBeginNode, FdtParseError> {
        match self.next(fdt)? {
            RawFdtEvent::BeginNode(node) => Ok(node),
            other => Err(FdtParseError::new(
                FdtErrorKind::BadToken(FDT_BEGIN_NODE),
                other.offset(),
            )),
        }
    }
}

/// Subtree cursor enforcing nesting and property ordering (no `FDT_PROP` before
/// root or after a child).
#[derive(Debug, Clone)]
pub(crate) struct RawSubtreeCursor {
    cursor: RawTokenCursor,
    depth: u32,
    props_allowed: bool,
    stopped: bool,
}

impl RawSubtreeCursor {
    pub(crate) fn new(node_offset: usize) -> Self {
        Self {
            cursor: RawTokenCursor::new(node_offset),
            depth: 0,
            props_allowed: false,
            stopped: false,
        }
    }

    pub(crate) const fn offset(&self) -> usize {
        self.cursor.offset()
    }

    /// Returns the next `(event, depth)` in the subtree.
    #[inline]
    pub(crate) fn next_event(
        &mut self,
        fdt: Fdt<'_>,
    ) -> Result<Option<(RawSubtreeEvent, usize)>, FdtParseError> {
        if self.stopped {
            return Ok(None);
        }
        match self.cursor.next_inner(fdt, self.props_allowed)? {
            RawFdtEvent::BeginNode(node) => {
                let node_depth = self.depth;
                self.depth = node_depth.checked_add(1).ok_or_else(|| {
                    FdtParseError::new(FdtErrorKind::MaxDepthExceeded, node.offset())
                })?;
                self.props_allowed = true;
                Ok(Some((
                    RawSubtreeEvent::BeginNode(node),
                    node_depth as usize,
                )))
            }
            RawFdtEvent::Property(prop) => {
                Ok(Some((RawSubtreeEvent::Property(prop), self.depth as usize)))
            }
            RawFdtEvent::EndNode(off) => {
                let Some(next_depth) = self.depth.checked_sub(1) else {
                    return Err(FdtParseError::new(
                        FdtErrorKind::BadToken(FDT_END_NODE),
                        off as usize,
                    ));
                };
                self.depth = next_depth;
                self.props_allowed = false;
                if next_depth == 0 {
                    self.stopped = true;
                }
                Ok(Some((RawSubtreeEvent::EndNode, next_depth as usize)))
            }
            RawFdtEvent::End(off) => Err(FdtParseError::new(
                FdtErrorKind::BadToken(FDT_END),
                off as usize,
            )),
        }
    }

    pub(crate) fn end_offset(mut self, fdt: Fdt<'_>) -> Result<usize, FdtParseError> {
        while self.next_event(fdt)?.is_some() {}
        Ok(self.offset())
    }
}
