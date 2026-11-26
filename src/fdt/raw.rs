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

    pub(crate) const fn offset_u32(self) -> u32 {
        self.offset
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

    pub(crate) const fn len(self) -> u32 {
        self.len
    }

    /// Updates `len` after an in-place resize (`fdt` is only used in
    /// `debug_assert!`).
    pub(crate) fn set_len(&mut self, fdt: Fdt<'_>, new_len: u32) {
        debug_assert!(
            self.value_offset()
                .checked_add(new_len as usize)
                .is_some_and(|end| end <= fdt.data.len())
        );
        self.len = new_len;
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

    pub(crate) const fn tag(self) -> u32 {
        match self {
            Self::BeginNode(_) => FDT_BEGIN_NODE,
            Self::Property(_) => FDT_PROP,
            Self::EndNode(_) => FDT_END_NODE,
            Self::End(_) => FDT_END,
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

    pub(crate) const fn from_u32(offset: u32) -> Self {
        Self { offset }
    }

    /// Starts right after the `FDT_BEGIN_NODE` tag and name at `node_offset`.
    pub(crate) fn node_body(fdt: Fdt<'_>, node_offset: usize) -> Result<Self, FdtParseError> {
        let mut cursor = Self::new(node_offset);
        cursor.enter_node(fdt)?;
        Ok(cursor)
    }

    /// Starts at the first child (or `FDT_END_NODE`) of `parent_offset`.
    pub(crate) fn node_children(fdt: Fdt<'_>, parent_offset: usize) -> Result<Self, FdtParseError> {
        let mut cursor = Self::node_body(fdt, parent_offset)?;
        cursor.skip_properties(fdt)?;
        Ok(cursor)
    }

    pub(crate) const fn offset(self) -> usize {
        self.offset as usize
    }

    fn advance_past_nops(
        &mut self,
        fdt: Fdt<'_>,
        max_bytes: usize,
    ) -> Result<(usize, Option<FdtToken>), FdtParseError> {
        let mut offset = self.offset as usize;
        let mut count = 0usize;
        let mut next_tok = None;
        while max_bytes - count >= FDT_TAGSIZE {
            let tok = fdt.read_token(offset)?;
            if tok != FdtToken::Nop {
                next_tok = Some(tok);
                break;
            }
            offset = offset
                .checked_add(FDT_TAGSIZE)
                .ok_or_else(|| FdtParseError::new(FdtErrorKind::InvalidOffset, offset))?;
            count += FDT_TAGSIZE;
        }
        self.offset = checked_u32(offset, FdtErrorKind::InvalidOffset, offset)?;
        Ok((count, next_tok))
    }

    fn peek_inner(self, fdt: Fdt<'_>, props_allowed: bool) -> Result<RawFdtEvent, FdtParseError> {
        let mut cur = self;
        let (_, tok) = cur.advance_past_nops(fdt, usize::MAX)?;
        let offset = cur.offset();
        let offset_u32 = cur.offset;
        match tok.expect("unbounded NOP skip terminates at a non-NOP token") {
            FdtToken::Nop => unreachable!(),
            FdtToken::BeginNode => {
                let name_start = offset + FDT_TAGSIZE;
                let end = fdt.find_string_end(name_start)?;
                let name_len = end - name_start - 1;
                Ok(RawFdtEvent::BeginNode(RawBeginNode {
                    offset: offset_u32,
                    name_len: checked_u32(name_len, FdtErrorKind::InvalidLength, name_start)?,
                }))
            }
            FdtToken::Prop => {
                if !props_allowed {
                    return Err(FdtParseError::new(FdtErrorKind::BadToken(FDT_PROP), offset));
                }
                let (header, _) =
                    FdtPropertyHeader::ref_from_prefix(fdt.data_at_offset(offset)?)
                        .map_err(|_e| FdtParseError::new(FdtErrorKind::InvalidLength, offset))?;
                let prop = RawProperty::new(fdt, offset, header.nameoff(), header.len())?;
                Ok(RawFdtEvent::Property(prop))
            }
            FdtToken::EndNode => Ok(RawFdtEvent::EndNode(offset_u32)),
            FdtToken::End => Ok(RawFdtEvent::End(offset_u32)),
        }
    }

    /// Peeks the next non-`NOP` token without advancing.
    pub(crate) fn peek(self, fdt: Fdt<'_>) -> Result<RawFdtEvent, FdtParseError> {
        self.peek_inner(fdt, true)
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

    /// Skips consecutive `FDT_NOP`s and returns bytes skipped.
    pub(crate) fn skip_nops(&mut self, fdt: Fdt<'_>) -> Result<usize, FdtParseError> {
        self.advance_past_nops(fdt, usize::MAX).map(|(n, _)| n)
    }

    /// Skips up to `max_bytes` of consecutive `FDT_NOP`s and returns bytes
    /// skipped.
    pub(crate) fn skip_nops_up_to(
        &mut self,
        fdt: Fdt<'_>,
        max_bytes: usize,
    ) -> Result<usize, FdtParseError> {
        self.advance_past_nops(fdt, max_bytes).map(|(n, _)| n)
    }

    /// Advances past a previously yielded item during mutable iteration.
    ///
    /// Relies on mutations never shifting bytes at or before `self.offset`, and
    /// removals overwriting the tag with at least one `FDT_NOP` (so skipping
    /// any NOPs means the item was removed; otherwise `skip_present` advances
    /// past it).
    pub(crate) fn advance_past_yielded(
        &mut self,
        fdt: Fdt<'_>,
        skip_present: impl FnOnce(&mut Self) -> Result<(), FdtParseError>,
    ) -> Result<(), FdtParseError> {
        if self.skip_nops(fdt)? == 0 {
            skip_present(self)?;
        }
        Ok(())
    }

    /// Consumes an `FDT_BEGIN_NODE` (skipping leading `NOP`s) and stops at its
    /// body.
    pub(crate) fn enter_node(&mut self, fdt: Fdt<'_>) -> Result<RawBeginNode, FdtParseError> {
        match self.next(fdt)? {
            RawFdtEvent::BeginNode(node) => Ok(node),
            other => Err(FdtParseError::new(
                FdtErrorKind::BadToken(other.tag()),
                other.offset(),
            )),
        }
    }

    /// Moves `self` to the next `FDT_PROP` (returning it), or to the first
    /// non-property token (`Ok(None)`).
    pub(crate) fn seek_property(
        &mut self,
        fdt: Fdt<'_>,
    ) -> Result<Option<RawProperty>, FdtParseError> {
        let event = self.peek(fdt)?;
        let off = event.offset();
        self.offset = checked_u32(off, FdtErrorKind::InvalidOffset, off)?;
        if let RawFdtEvent::Property(prop) = event {
            Ok(Some(prop))
        } else {
            Ok(None)
        }
    }

    /// Reads the next `FDT_PROP` and advances past it, or stops at the first
    /// non-property token.
    pub(crate) fn next_property(
        &mut self,
        fdt: Fdt<'_>,
    ) -> Result<Option<RawProperty>, FdtParseError> {
        let prop = self.seek_property(fdt)?;
        if let Some(prop) = prop {
            let next = prop.next_offset();
            self.offset = checked_u32(next, FdtErrorKind::InvalidOffset, next)?;
        }
        Ok(prop)
    }

    /// Peeks the next child node, returning `None` at `FDT_END_NODE`.
    pub(crate) fn peek_child(self, fdt: Fdt<'_>) -> Result<Option<RawBeginNode>, FdtParseError> {
        match self.peek(fdt)? {
            RawFdtEvent::BeginNode(child) => Ok(Some(child)),
            RawFdtEvent::EndNode(_) => Ok(None),
            other => Err(FdtParseError::new(
                FdtErrorKind::BadToken(other.tag()),
                other.offset(),
            )),
        }
    }

    /// Skips consecutive `FDT_PROP` (and `NOP`) tokens.
    pub(crate) fn skip_properties(&mut self, fdt: Fdt<'_>) -> Result<(), FdtParseError> {
        while self.next_property(fdt)?.is_some() {}
        Ok(())
    }

    /// Skips the node subtree at `self.offset`, stopping after its matching
    /// `FDT_END_NODE`.
    pub(crate) fn skip_node(&mut self, fdt: Fdt<'_>) -> Result<(), FdtParseError> {
        let end = RawSubtreeCursor::from_u32(self.offset).end_offset(fdt)?;
        self.offset = checked_u32(end, FdtErrorKind::InvalidOffset, end)?;
        Ok(())
    }
}

/// Shared state machine for property and child iterators (`Start`, `Active`, or
/// `Done`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum CursorState {
    Start(u32),
    Active(RawTokenCursor),
    Done,
}

impl CursorState {
    pub(crate) fn start(offset: usize) -> Self {
        Self::Start(u32::try_from(offset).expect("Fdt should be valid"))
    }

    pub(crate) fn step<T>(
        &mut self,
        init: impl FnOnce(usize) -> Result<RawTokenCursor, FdtParseError>,
        advance: impl FnOnce(&mut RawTokenCursor) -> Result<(), FdtParseError>,
        yield_next: impl FnOnce(
            &mut RawTokenCursor,
        ) -> Result<Option<(T, RawTokenCursor)>, FdtParseError>,
    ) -> Option<T> {
        let mut cursor = match core::mem::replace(self, Self::Done) {
            Self::Start(off) => init(off as usize).expect("Fdt should be valid"),
            Self::Active(mut c) => {
                advance(&mut c).expect("Fdt should be valid");
                c
            }
            Self::Done => return None,
        };
        let (item, next_cursor) = yield_next(&mut cursor).expect("Fdt should be valid")?;
        *self = Self::Active(next_cursor);
        Some(item)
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
        Self::from_u32(u32::try_from(node_offset).expect("Fdt should be valid"))
    }

    pub(crate) const fn from_u32(node_offset: u32) -> Self {
        Self {
            cursor: RawTokenCursor::from_u32(node_offset),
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
